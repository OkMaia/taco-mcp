"""Ajuste do dia inteiro (ferramenta MCP fit_day).

A fit_meals ajusta cada refeição sozinha; com medidas caseiras inteiras, os
erros de cada refeição se somam no dia. A fit_day recebe o dia todo (meta do
dia, meta de referência de cada refeição e as opções escolhidas pelo modelo) e
fecha calorias e proteína do DIA com uma busca por programação dinâmica nas
refeições, usando só quantidades inteiras de medida caseira.

O dia N é a opção N de cada refeição. Para cada dia:
1. cada item vira uma grade de porções em medida caseira inteira
   (step_g / min_g / max_g, ajustados à medida da tabela);
2. cada refeição vira um conjunto de combinações (agrupadas por faixa de
   kcal/proteína), de preferência até o teto de kcal da refeição;
3. a busca escolhe uma combinação por refeição que fecha o dia, preferindo
   refeições perto da meta de referência e carboidrato parecido com o do dia 1;
4. se o dia não fecha, uma segunda rodada automática dá margem extra
   (carboidrato +2 medidas, proteína +1 medida) e fica com ela se melhorar.
Quando o dia não fecha, a saída traz uma dica objetiva do que trocar.
"""

from __future__ import annotations

import itertools
from typing import Any, Optional

from .db import TacoDB
from .fit_meals import (
    ROLE_DEFAULTS,
    VALID_ROLES,
    calculate_household_measure,
    check_exact_match,
    load_household_measures,
    resolve_food,
)

DEFAULT_MEAL_KCAL_CAP = 650.0
DEFAULT_MAX_EGGS_PER_DAY = 2
DEFAULT_TOLERANCE = {"kcal_pct": 5.0, "protein_min_pct": 0.0, "protein_max_pct": 10.0}
# A tela do app mostra a proteína de cada refeição arredondada para baixo, e a soma
# pode perder até ~1 g por refeição. Por isso a busca prefere ficar este tanto acima
# do piso (preferência, não regra: o "ok" continua sendo a régua da tolerância).
DEFAULT_PROTEIN_AIM_G_PER_MEAL = 1.0
PROTEIN_AIM_WEIGHT = 3.0
DEFAULT_CARB_SIMILARITY_PCT = 10.0
MAX_DAYS = 3
MAX_MEALS = 6
MAX_ITEMS_PER_OPTION = 10
MAX_COMBOS_PER_OPTION = 60000

# Faixas da busca (as mesmas das simulações validadas).
KCAL_BUCKET = 15.0
PROTEIN_BUCKET = 3.0
CARB_BUCKET = 8.0

EGG_FOOD_IDS = frozenset({488, 489, 490})
EGG_UNIT_G = 50.0

MEAL_LABELS = {
    "cafe": "café da manhã",
    "café": "café da manhã",
    "cafe_da_manha": "café da manhã",
    "café_da_manhã": "café da manhã",
    "almoco": "almoço",
    "almoço": "almoço",
    "lanche": "lanche",
    "jantar": "jantar",
    "ceia": "ceia",
}


class FitDayError(ValueError):
    """Entrada inválida para a fit_day."""


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------


def _num(value: Any, field: str, *, required: bool = False, minimum: float = 0.0) -> Optional[float]:
    if value is None:
        if required:
            raise FitDayError(f"campo obrigatório ausente: {field}")
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise FitDayError(f"campo {field} precisa ser número")
    if out < minimum:
        raise FitDayError(f"campo {field} não pode ser menor que {minimum:g}")
    return out


def _parse_day_target(arguments: dict[str, Any]) -> dict[str, float]:
    raw = arguments.get("day_target")
    if not isinstance(raw, dict):
        raise FitDayError("campo obrigatório ausente: day_target")
    kcal = _num(raw.get("kcal"), "day_target.kcal", required=True, minimum=1)
    protein = _num(raw.get("protein_g"), "day_target.protein_g", required=True)
    sweet = raw.get("sweet_reserve") or {}
    if not isinstance(sweet, dict):
        raise FitDayError("day_target.sweet_reserve precisa ser objeto {kcal, carb_g, fat_g}")
    tol_raw = raw.get("tolerance") or arguments.get("tolerance") or {}
    tol = dict(DEFAULT_TOLERANCE)
    for key in tol:
        if tol_raw.get(key) is not None:
            tol[key] = float(tol_raw[key])
    aim = tol_raw.get("protein_aim_g_per_meal")
    tol["protein_aim_g_per_meal"] = DEFAULT_PROTEIN_AIM_G_PER_MEAL if aim is None else max(0.0, float(aim))
    return {
        "kcal": kcal,
        "protein_g": protein,
        "sweet_kcal": _num(sweet.get("kcal"), "sweet_reserve.kcal") or 0.0,
        "sweet_carb_g": _num(sweet.get("carb_g"), "sweet_reserve.carb_g") or 0.0,
        "sweet_fat_g": _num(sweet.get("fat_g"), "sweet_reserve.fat_g") or 0.0,
        **tol,
    }


def _option_items(option: Any) -> list[dict[str, Any]]:
    if isinstance(option, dict):
        option = option.get("items")
    if not isinstance(option, list):
        raise FitDayError("cada opção precisa ser uma lista de itens (ou {items: [...]})")
    if len(option) > MAX_ITEMS_PER_OPTION:
        raise FitDayError(f"no máximo {MAX_ITEMS_PER_OPTION} itens por opção")
    items = []
    for it in option:
        if not isinstance(it, dict) or it.get("food") in (None, ""):
            raise FitDayError("cada item precisa de 'food' e 'role'")
        role = str(it.get("role", "")).strip().lower()
        if role not in VALID_ROLES:
            raise FitDayError(f"role inválido '{it.get('role')}' em {it.get('food')}: use {sorted(VALID_ROLES)}")
        items.append({**it, "role": role})
    return items


def _parse_meals(arguments: dict[str, Any], default_cap: float) -> list[dict[str, Any]]:
    raw = arguments.get("meals")
    if not isinstance(raw, list) or not raw:
        raise FitDayError("campo obrigatório ausente: meals (lista de refeições)")
    if len(raw) > MAX_MEALS:
        raise FitDayError(f"no máximo {MAX_MEALS} refeições")
    meals = []
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            raise FitDayError("cada refeição precisa ser um objeto")
        mid = str(m.get("id") or f"refeicao_{i + 1}")
        target = m.get("target") or {}
        tk = _num(target.get("kcal"), f"{mid}.target.kcal", required=True, minimum=1)
        options = m.get("options")
        if not isinstance(options, list) or not options:
            raise FitDayError(f"refeição {mid} sem opções")
        if len(options) > MAX_DAYS:
            raise FitDayError(f"refeição {mid}: no máximo {MAX_DAYS} opções")
        meals.append({
            "id": mid,
            "target_kcal": tk,
            "target_protein": _num(target.get("protein_g"), f"{mid}.target.protein_g") or 0.0,
            "cap": _num(m.get("kcal_cap"), f"{mid}.kcal_cap") or default_cap,
            "options": [_option_items(o) for o in options],
        })
    return meals


# ---------------------------------------------------------------------------
# Alimentos e grades de porção
# ---------------------------------------------------------------------------


# Limites padrão por alimento (a mesma tabela que o prompt "Dimensionar porções"
# mandava copiar em cada item). Quem chama pode mandar só food e role: os campos
# que faltarem saem daqui. Campo enviado na chamada sempre vale mais.
# nome: (step_g, min_g, max_g); max_g None = teto padrão do papel (role).
PORTION_DEFAULTS: dict[str, tuple[float, float, Optional[float]]] = {
    "arroz cozido": (25, 50, 150),
    "arroz integral cozido": (25, 50, 150),
    "feijão carioca cozido": (65, 65, 195),
    "macarrão cozido": (70, 70, 210),
    "batata inglesa cozida": (140, 140, 280),
    "batata doce cozida": (50, 100, 200),
    "mandioca cozida": (100, 100, 200),
    "pão de forma": (25, 25, 100),
    "pão francês": (50, 50, 100),
    "cuscuz de milho cozido": (80, 80, 160),
    "tapioca": (20, 40, 80),
    "aveia": (15, 15, 30),
    "ovo de galinha inteiro cozido": (50, 50, 100),
    "queijo minas frescal": (30, 30, 90),
    "ricota": (30, 30, 60),
    "queijo cottage": (30, 60, 120),
    "iogurte natural": (170, 170, 170),
    "whey protein concentrado": (30, 30, 30),
    "whey protein isolado": (30, 30, 30),
    "peito de frango grelhado": (100, 100, 200),
    "peito de frango desfiado": (50, 50, 150),
    "patinho grelhado": (100, 100, 200),
    "merluza assada": (100, 100, 200),
    "sardinha assada": (50, 100, 200),
    "atum em conserva": (20, 60, 120),
    "brócolis cozido": (30, 60, 150),
    "abobrinha cozida": (25, 50, 150),
    "vagem cozida": (20, 40, 120),
    "azeite": (10, 0, 10),
    # Legumes e carnes fora da tabela do prompt: passo de 1 medida, sem teto próprio.
    "cenoura cozida": (25, 25, None),
    "couve-flor cozida": (30, 30, None),
    "chuchu cozido": (25, 25, None),
    "músculo cozido": (100, 100, None),
    # Frutas: sempre a unidade (ou fatia) inteira.
    "maçã": (130, 130, 130),
    "laranja": (130, 130, 130),
    "pera": (130, 130, 130),
    "tangerina": (100, 100, 100),
    "banana nanica": (70, 70, 70),
    "morango": (120, 120, 120),
    "melão": (100, 100, 100),
    "abacaxi": (80, 80, 80),
    "melancia": (200, 200, 200),
    "pitaya": (100, 100, 100),
    "mamão papaia": (140, 140, 140),
    "kiwi": (100, 100, 100),
}


# Alimento fora de PORTION_DEFAULTS e sem medida caseira na base: passo de
# "1 medida comum" por papel (o prompt antigo mandava isso em cada item).
# papel: (step_g, min_g, max_g)
FALLBACK_BY_ROLE: dict[str, tuple[float, float, Optional[float]]] = {
    "protein": (50, 100, 200),
    "carb": (25, 25, 150),
    "veg": (25, 25, None),
    "fruit": (100, 100, 100),
    "fat": (10, 0, 10),
}


class _FoodCache:
    def __init__(self, db: TacoDB):
        self.db = db
        self.hm = load_household_measures()
        self._cache: dict[str, Optional[dict[str, Any]]] = {}
        self._defaults_by_id: Optional[dict[int, tuple[float, float, Optional[float]]]] = None

    def defaults_for(self, food_id: int) -> Optional[tuple[float, float, Optional[float]]]:
        """Limites padrão do alimento (PORTION_DEFAULTS), achados pelo mesmo id da TACO."""
        if self._defaults_by_id is None:
            by_id: dict[int, tuple[float, float, Optional[float]]] = {}
            for name, limits in PORTION_DEFAULTS.items():
                fid, _, per100, _, _ = resolve_food(self.db, name)
                if fid is not None and per100 is not None and fid not in by_id:
                    by_id[fid] = limits
            self._defaults_by_id = by_id
        return self._defaults_by_id.get(food_id)

    def get(self, food: Any) -> Optional[dict[str, Any]]:
        key = str(food).strip().lower()
        if key not in self._cache:
            fid, desc, per100, _, suggestions = resolve_food(self.db, food)
            if fid is None or per100 is None:
                self._cache[key] = {"missing": True, "suggestions": suggestions}
            else:
                exact, note, _alts = check_exact_match(food, fid, desc, self.db)
                self._cache[key] = {
                    "missing": False,
                    "id": fid,
                    "name": desc,
                    "k": (per100.kcal or 0.0) / 100.0,
                    "p": (per100.protein_g or 0.0) / 100.0,
                    "c": (per100.carbs_g or 0.0) / 100.0,
                    "f": (per100.fat_g or 0.0) / 100.0,
                    "exact": exact,
                    "note": note,
                    "unit_g": (self.hm.get(fid) or {}).get("grams_per_unit"),
                    "egg": fid in EGG_FOOD_IDS,
                }
        return self._cache[key]


def _is_whole_measure(food: dict[str, Any], grams: float, hm: dict) -> bool:
    if grams <= 0:
        return True
    h = calculate_household_measure(food["id"], grams, hm)
    return h is not None and h.note is None


def _grid(item: dict[str, Any], food: dict[str, Any], hm: dict, extra: bool) -> list[float]:
    """Porções possíveis do item, só em medida caseira inteira."""
    role = item["role"]
    defaults = ROLE_DEFAULTS[role]
    unit = food.get("unit_g")
    step = item.get("step_g") or unit or defaults["step_g"]
    step = float(step)
    lo = item.get("min_g")
    hi = item.get("max_g")
    lo = float(lo) if lo is not None else (step if role in ("protein", "veg") else 0.0)
    if hi is not None:
        hi = float(hi)
    else:
        hi = max(lo, defaults["max_g"] if role != "fruit" else lo or step)
        if role in ("protein", "veg", "carb"):
            hi = max(hi, lo + 2 * step)
    hi = max(hi, lo)
    if extra and lo < hi:
        # Segunda rodada: margem extra só em quem tem faixa de porção.
        if role == "carb":
            hi += 2 * step
        elif role == "protein" and not food["egg"]:
            hi += step

    values = []
    x = lo
    while x <= hi + 1e-6:
        values.append(round(x, 1))
        x += step
    if not values:
        values = [lo]

    if unit:
        whole = [g for g in values if _is_whole_measure(food, g, hm)]
        if not whole:
            # A faixa pedida não cai em medida inteira: usa o múltiplo da medida
            # mais perto de cada valor (nunca zero quando o mínimo é positivo).
            snapped = set()
            for g in values:
                q = round(g / unit)
                if q == 0 and g > 0:
                    q = 1
                snapped.add(round(q * unit, 1))
            whole = sorted(snapped)
        values = whole
    return values


# ---------------------------------------------------------------------------
# Busca
# ---------------------------------------------------------------------------


def _meal_candidates(prepared: list[tuple[dict, dict, list[float]]], target_kcal: float, cap: float):
    """Combinações de porções da refeição, uma por faixa (kcal, proteína, ovos)."""
    if not prepared:
        return [(0.0, 0.0, 0.0, 0.0, 0.0, 0, ())], False

    n_combos = 1
    for _, _, g in prepared:
        n_combos *= len(g)
    if n_combos > MAX_COMBOS_PER_OPTION:
        raise FitDayError("combinações demais numa opção: reduza a faixa (min_g/max_g) ou aumente step_g")

    rows = []
    for combo in itertools.product(*[g for _, _, g in prepared]):
        k = p = c = f = 0.0
        eggs = 0
        for grams, (_, food, _) in zip(combo, prepared):
            k += grams * food["k"]
            p += grams * food["p"]
            c += grams * food["c"]
            f += grams * food["f"]
            if food["egg"]:
                eggs += int(round(grams / EGG_UNIT_G))
        rows.append((k, p, c, f, eggs, combo))

    # Preferência: até o teto e numa faixa razoável da meta; relaxa se nada couber.
    over_cap = False
    for level in (0, 1, 2):
        best: dict[tuple, tuple] = {}
        for k, p, c, f, eggs, combo in rows:
            if level == 0 and (k > cap or k < 0.4 * target_kcal or k > 1.8 * target_kcal):
                continue
            if level == 1 and k > cap:
                continue
            key = (round(k / KCAL_BUCKET), round(p / PROTEIN_BUCKET), eggs)
            cost = abs(k - target_kcal) / target_kcal
            if key not in best or cost < best[key][0]:
                best[key] = (cost, k, p, c, f, eggs, combo)
        if best:
            over_cap = level == 2
            return list(best.values()), over_cap
    return [], over_cap


def _search_day(meal_cands: list[list[tuple]], dt: dict[str, float], max_eggs: int, carb_ref: Optional[float]):
    states: dict[tuple, tuple] = {(0, 0, 0, 0): (0.0, 0.0, 0.0, 0.0, 0.0, 0, ())}
    for idx, cands in enumerate(meal_cands):
        nxt: dict[tuple, tuple] = {}
        for s, K, P, C, F, E, path in states.values():
            for ci, (cost, k, p, c, f, e, _) in enumerate(cands):
                e2 = E + e
                if e2 > max_eggs:
                    continue
                K2, P2, C2 = K + k, P + p, C + c
                key = (
                    round(K2 / KCAL_BUCKET),
                    round(P2 / PROTEIN_BUCKET),
                    round(C2 / CARB_BUCKET) if carb_ref else 0,
                    e2,
                )
                s2 = s + cost
                if key not in nxt or s2 < nxt[key][0]:
                    nxt[key] = (s2, K2, P2, C2, F + f, e2, path + (ci,))
        if not nxt:
            # Nenhuma combinação respeita o limite de ovos: segue sem o limite.
            return _search_day(meal_cands, dt, 10 ** 6, carb_ref)
        states = nxt

    p_min = dt["protein_g"] * (1 + dt["protein_min_pct"] / 100.0)
    p_max = dt["protein_g"] * (1 + dt["protein_max_pct"] / 100.0)
    # Alvo de proteína um pouco acima do piso (ver DEFAULT_PROTEIN_AIM_G_PER_MEAL),
    # sem passar do teto.
    p_aim = min(p_min + dt.get("protein_aim_g_per_meal", 0.0) * len(meal_cands), p_max)
    best = None
    for s, K, P, C, F, E, path in states.values():
        day_k = K + dt["sweet_kcal"]
        dk = 100.0 * (day_k - dt["kcal"]) / dt["kcal"]
        ok = abs(dk) <= dt["kcal_pct"] and p_min <= P <= p_max
        carb_pen = 0.0
        if carb_ref:
            dc = abs(C + dt["sweet_carb_g"] - carb_ref) / carb_ref * 100.0
            carb_pen = 0.0 if dc <= 4.5 else (dc - 4.5) * 2
        pen = (
            (0 if ok else 50)
            + abs(dk)
            + max(0.0, p_min - P)
            + max(0.0, P - p_max)
            + (max(0.0, p_aim - P) * PROTEIN_AIM_WEIGHT if ok else 0.0)
            + s * 5
            + carb_pen
        )
        if best is None or pen < best[0]:
            best = (pen, ok, dk, K, P, C, F, E, path)
    return best


def _with_defaults(item: dict[str, Any], food: dict[str, Any], cache: "_FoodCache") -> dict[str, Any]:
    """Completa step_g, min_g e max_g que faltarem com PORTION_DEFAULTS.

    O que veio na chamada vale mais. Item com min_g e sem max_g (proteína
    "min 100 g" de quem usa caneta) fica sem teto, como antes.
    """
    if item["role"] == "free":
        return item
    limits = cache.defaults_for(food["id"])
    if not limits:
        if food.get("unit_g") or food.get("egg") or item["role"] not in FALLBACK_BY_ROLE:
            return item
        limits = FALLBACK_BY_ROLE[item["role"]]
    step, lo, hi = limits
    merged = dict(item)
    if merged.get("step_g") is None:
        merged["step_g"] = step
    has_min = merged.get("min_g") is not None
    has_max = merged.get("max_g") is not None
    if not has_min:
        merged["min_g"] = lo
    if not has_max and not has_min and hi is not None:
        merged["max_g"] = hi
    return merged


def _fit_one_day(day_meals, dt, cache, hm, max_eggs, carb_ref, extra):
    meal_cands = []
    meal_info = []
    for meal, items in day_meals:
        prepared = []
        for it in items:
            if it["role"] == "free":
                continue
            food = cache.get(it["food"])
            if food is None or food["missing"]:
                continue
            prepared.append((it, food, _grid(_with_defaults(it, food, cache), food, hm, extra)))
        cands, over_cap = _meal_candidates(prepared, meal["target_kcal"], meal["cap"])
        meal_cands.append(cands)
        meal_info.append((meal, items, prepared, over_cap))
    best = _search_day(meal_cands, dt, max_eggs, carb_ref)
    return best, meal_cands, meal_info


# ---------------------------------------------------------------------------
# Saída
# ---------------------------------------------------------------------------


def _r(x: float, nd: int = 1):
    v = round(x, nd)
    return int(v) if float(v).is_integer() else v


def _measure_text(food: dict[str, Any], grams: float, hm: dict) -> Optional[str]:
    h = calculate_household_measure(food["id"], grams, hm)
    if h is None:
        return None
    qty = h.quantity
    if isinstance(qty, float):
        qty = str(qty).replace(".", ",")
    return f"{qty} {h.unit}"


def _meal_label(mid: str) -> str:
    key = mid.lower().split("_opcao")[0]
    return MEAL_LABELS.get(key, mid)


# Proteína "magra" de referência (g de proteína por kcal), perto do frango grelhado.
LEAN_P_PER_KCAL = 0.21
# Proteína "fraca" (g de proteína por 100 g): tofu, iogurte. Abaixo disso,
# a dica pede troca por fonte mais concentrada em vez de porção maior.
WEAK_PROTEIN_G_PER_100G = 10.0
MAIN_MEALS = ("almoco", "almoço", "jantar")


def _is_main_meal(meal_id: str) -> bool:
    return any(k in meal_id.lower() for k in MAIN_MEALS)


def _lean_swap(meal_id: str, food: dict[str, Any]) -> str:
    """Proteína mais magra para sugerir, sem levar proteína de almoço para o café."""
    name = food["name"].lower()
    if _is_main_meal(meal_id):
        if "frango" in name:
            return "merluza ou tilápia"
        if "merluza" in name:
            return "peito de frango grelhado"
        return "peito de frango grelhado ou merluza"
    if "whey" in name:
        return "clara de ovo"
    return "whey protein ou clara de ovo"


def _tip(dt, chosen, ok, dk, P) -> Optional[str]:
    """Dica objetiva do que trocar quando o dia não fecha."""
    if ok:
        return None
    p_min = dt["protein_g"] * (1 + dt["protein_min_pct"] / 100.0)
    p_max = dt["protein_g"] * (1 + dt["protein_max_pct"] / 100.0)
    tol = dt["kcal_pct"]
    k_low, k_high = dk < -tol, dk > tol
    p_low, p_high = P < p_min - 1e-6, P > p_max + 1e-6
    k_gap = abs(dk) - tol  # % fora da faixa
    k_gap_kcal = dt["kcal"] * k_gap / 100.0

    used = [x for x in chosen if x[3] > 0]

    def where(x):
        return f"{x[1]['food']} ({_meal_label(x[0]['id'])})"

    def at_max(role):
        return [x for x in used if x[1]["role"] == role and x[3] >= x[5] - 1e-6]

    def fatty_protein():
        """Proteína que mais 'gasta' calorias para a proteína que entrega."""
        prots = [x for x in used if x[1]["role"] == "protein"]
        if not prots:
            return None

        def excess(x):
            kcal = x[3] * x[2]["k"]
            prot = x[3] * x[2]["p"]
            return kcal - prot / LEAN_P_PER_KCAL

        best = max(prots, key=excess)
        return best if excess(best) > 0 else None

    def swap_fatty(prefix):
        x = fatty_protein()
        if x is None:
            return None
        return f"{prefix}: troque {where(x)} por {_lean_swap(x[0]['id'], x[2])}"

    tips: list[str] = []
    if p_low:
        falta = p_min - P
        if k_high or k_gap > -2:
            t = swap_fatty(f"falta proteína (~{falta:.0f} g) e não cabe mais caloria")
            if t:
                tips.append(t)
        if not tips:
            mx = at_max("protein")
            if mx:
                # Nunca sugerir passar do máximo da tabela: porção exagerada
                # (tofu 450 g, merluza 400 g) é pior que proteína um pouco abaixo.
                weak = sorted(
                    [x for x in mx if x[2]["p"] * 100 < WEAK_PROTEIN_G_PER_100G], key=lambda x: x[2]["p"]
                )
                x = fatty_protein()
                if weak:
                    t = (
                        f"falta proteína (~{falta:.0f} g): troque {where(weak[0])} por uma proteína mais "
                        "concentrada que a pessoa coma (frango, peixe, carne, ovo, queijo ou whey)"
                    )
                elif x is not None:
                    t = f"falta proteína (~{falta:.0f} g): troque {where(x)} por {_lean_swap(x[0]['id'], x[2])}"
                else:
                    t = (
                        f"falta proteína (~{falta:.0f} g) com as porções no máximo da tabela: "
                        "mantenha o resultado, não aumente porções"
                    )
                tips.append(t)
            else:
                t = swap_fatty(f"falta proteína (~{falta:.0f} g)")
                tips.append(t or f"falta proteína (~{falta:.0f} g): inclua uma fonte de proteína magra (frango, ovo, whey ou iogurte)")
    elif p_high:
        sobra = P - p_max
        prots = sorted(
            [x for x in used if x[1]["role"] == "protein"], key=lambda x: x[3] * x[2]["p"], reverse=True
        )
        t = f"proteína acima (~{sobra:.0f} g)"
        if prots:
            x = prots[0]
            step = x[1].get("step_g") or x[2].get("unit_g") or 0
            if x[3] <= x[4] + 1e-6 and x[4] - step >= step - 1e-6:
                t += f": reduza o mínimo de {where(x)}"
            else:
                t += f": troque {where(x)} por uma proteína com menos proteína por porção (ex.: patinho por merluza, queijo por ovo)"
            if k_low:
                t += " e aumente o carboidrato"
        tips.append(t)

    if k_high and not tips:
        sobra = k_gap_kcal
        if P <= p_min * 1.03:
            t = swap_fatty(f"calorias acima (~{sobra:.0f} kcal) porque a proteína só fecha com porções grandes")
            if t:
                tips.append(t)
        if not tips:
            parts = []
            fats = [x for x in used if x[1]["role"] == "fat"]
            if fats:
                parts.append(f"tire {where(fats[0])}")
            reducible = [
                x for x in used
                if x[1]["role"] in ("carb", "fruit") and x[4] < x[5] - 1e-6 and x[3] <= x[4] + 1e-6 and x[4] > 0
            ]
            if reducible:
                parts.append(f"reduza o mínimo de {where(reducible[0])}")
            heavy = sorted(
                [x for x in used if x[1]["role"] in ("carb", "fruit")], key=lambda x: x[3] * x[2]["k"], reverse=True
            )
            if heavy and len(parts) < 2:
                parts.append(f"troque {where(heavy[0])} por uma opção mais leve")
            tips.append(f"calorias acima (~{sobra:.0f} kcal): " + " ou ".join(parts or ["troque um alimento por uma opção mais leve"]))
    elif k_low:
        falta = k_gap_kcal
        parts = []
        mx = at_max("carb")
        if mx:
            parts.append(f"acrescente outro carboidrato na refeição de {where(mx[0])} (sem aumentar o máximo dele)")
        fruits = [x for x in used if x[1]["role"] == "fruit"]
        if fruits:
            parts.append(f"troque {where(fruits[0])} por pão ou outro carboidrato")
        if not parts:
            parts.append("inclua uma fonte de carboidrato (arroz, pão, batata ou fruta)")
        tips.append(f"falta carboidrato (~{falta:.0f} kcal): " + " ou ".join(parts))
    return "; ".join(tips) if tips else None


def fit_day(db: TacoDB, arguments: dict[str, Any]) -> dict[str, Any]:
    """Calcula as porções dos dias (dia N = opção N de cada refeição)."""
    if not isinstance(arguments, dict):
        raise FitDayError("entrada precisa ser um objeto")
    dt = _parse_day_target(arguments)
    default_cap = _num(arguments.get("meal_kcal_cap"), "meal_kcal_cap") or DEFAULT_MEAL_KCAL_CAP
    max_eggs = int(arguments.get("max_eggs_per_day", DEFAULT_MAX_EGGS_PER_DAY))
    carb_sim = _num(arguments.get("carb_similarity_pct"), "carb_similarity_pct")
    carb_sim = DEFAULT_CARB_SIMILARITY_PCT if carb_sim is None else carb_sim
    meals = _parse_meals(arguments, default_cap)

    cache = _FoodCache(db)
    hm = cache.hm

    warnings: list[str] = []
    for meal in meals:
        for opt in meal["options"]:
            for it in opt:
                if it["role"] == "free":
                    continue
                food = cache.get(it["food"])
                if food["missing"]:
                    msg = f"alimento não encontrado: {it['food']}"
                    if food["suggestions"]:
                        msg += f" (sugestões: {', '.join(food['suggestions'])})"
                    if msg not in warnings:
                        warnings.append(msg)

    n_days = max(len(m["options"]) for m in meals)
    days_out = []
    carb_ref: Optional[float] = None
    for d in range(n_days):
        day_meals = [(m, m["options"][d % len(m["options"])]) for m in meals]
        best, cands, info = _fit_one_day(day_meals, dt, cache, hm, max_eggs, carb_ref if carb_sim > 0 else None, False)
        round_n = 1
        if not best[1]:
            best2, cands2, info2 = _fit_one_day(day_meals, dt, cache, hm, max_eggs, carb_ref if carb_sim > 0 else None, True)

            def miss(b):
                p_min = dt["protein_g"] * (1 + dt["protein_min_pct"] / 100.0)
                return abs(b[2]) + max(0.0, p_min - b[4])

            if best2[1] or miss(best2) < miss(best):
                best, cands, info, round_n = best2, cands2, info2, 2

        _, ok, dk, K, P, C, F, E, path = best
        chosen = []
        meals_out = []
        for (meal, items, prepared, over_cap), cand_list, ci in zip(info, cands, path):
            cost, k, p, c, f, e, combo = cand_list[ci]
            grams_by_item = {id(it): g for (it, _, _), g in zip(prepared, combo)}
            items_out = []
            for it in items:
                if it["role"] == "free":
                    items_out.append({"food": it["food"], "measure": "à vontade"})
                    continue
                food = cache.get(it["food"])
                if food["missing"]:
                    items_out.append({"food": it["food"], "error": "não encontrado"})
                    continue
                g = grams_by_item.get(id(it), 0.0)
                grid = next(gr for (i2, _, gr) in prepared if i2 is it)
                lo = float(it["min_g"]) if it.get("min_g") is not None else grid[0]
                hi = float(it["max_g"]) if it.get("max_g") is not None else grid[-1]
                chosen.append((meal, it, food, g, lo, hi))
                row: dict[str, Any] = {"food": it["food"], "id": food["id"], "g": _r(g, 0)}
                if g > 0:
                    m_txt = _measure_text(food, g, hm)
                    if m_txt:
                        row["measure"] = m_txt
                if not food["exact"]:
                    row["name"] = food["name"]
                    row["exact_match"] = False
                if it.get("max_g") is not None and g > float(it["max_g"]) + 1e-6:
                    row["above_max"] = True
                items_out.append(row)
            meal_row = {
                "id": meal["id"],
                "kcal": _r(k, 0),
                "protein_g": _r(p),
                "carb_g": _r(c),
                "fat_g": _r(f),
                "items": items_out,
            }
            if k > meal["cap"] + 1e-6 or over_cap:
                meal_row["over_cap"] = True
            meals_out.append(meal_row)

        day_k = K + dt["sweet_kcal"]
        day_c = C + dt["sweet_carb_g"]
        if carb_ref is None and day_c > 0:
            carb_ref = day_c
        day_row: dict[str, Any] = {
            "day": d + 1,
            "ok": ok,
            "round": round_n,
            "kcal": _r(day_k, 0),
            "protein_g": _r(P),
            "carb_g": _r(day_c),
            "fat_g": _r(F + dt["sweet_fat_g"]),
            "kcal_dev_pct": _r(dk),
        }
        if dt["sweet_kcal"]:
            day_row["sweet_reserve_kcal"] = _r(dt["sweet_kcal"], 0)
        tip = _tip(dt, chosen, ok, dk, P)
        if E > max_eggs:
            # A escolha obriga mais ovos que o limite (ex.: ovo com mínimo em 3 refeições).
            day_row["eggs_over_limit"] = E
        if tip:
            day_row["tip"] = tip
        day_row["meals"] = meals_out
        days_out.append(day_row)

    if carb_ref:
        carbs = [d["carb_g"] for d in days_out]
        spread = 100.0 * (max(carbs) - min(carbs)) / min(carbs) if min(carbs) > 0 else 0.0
    else:
        spread = 0.0

    out: dict[str, Any] = {
        "target": {
            "kcal": _r(dt["kcal"], 0),
            "protein_g": _r(dt["protein_g"]),
            "kcal_range": [_r(dt["kcal"] * (1 - dt["kcal_pct"] / 100.0), 0), _r(dt["kcal"] * (1 + dt["kcal_pct"] / 100.0), 0)],
            "protein_range": [
                _r(dt["protein_g"] * (1 + dt["protein_min_pct"] / 100.0)),
                _r(dt["protein_g"] * (1 + dt["protein_max_pct"] / 100.0)),
            ],
        },
        "days_ok": sum(1 for d in days_out if d["ok"]),
        "carb_spread_pct": _r(spread),
        "days": days_out,
    }
    if warnings:
        out["warnings"] = warnings
    return out
