"""Testes da ferramenta fit_day (ajuste do dia inteiro)."""

import json
import math
import time
from pathlib import Path

import pytest

from taco_mcp.db import TacoDB
from taco_mcp.fit_day import FitDayError, fit_day
from taco_mcp.fit_meals import calculate_household_measure, load_household_measures, resolve_food

FIXTURE = Path(__file__).parent / "fixtures" / "fit_day_regressao.json"
EGG_IDS = {488, 489, 490}


@pytest.fixture(scope="module")
def db() -> TacoDB:
    db_path = Path(__file__).parent.parent / "data" / "processed" / "taco.sqlite"
    if not db_path.exists():
        pytest.skip("Database not built. Run scripts/build_db.py first.")
    return TacoDB(db_path=db_path)


# --- Itens no formato do prompt (tabela de medidas caseiras) ---------------

def frango(min_g=100):
    return {"food": "peito de frango grelhado", "role": "protein", "step_g": 100, "min_g": min_g, "max_g": 200}


def patinho(min_g=100):
    return {"food": "patinho grelhado", "role": "protein", "step_g": 100, "min_g": min_g, "max_g": 200}


def merluza(min_g=100):
    return {"food": "merluza assada", "role": "protein", "step_g": 100, "min_g": min_g, "max_g": 200}


ARROZ = {"food": "arroz cozido", "role": "carb", "step_g": 25, "min_g": 50, "max_g": 150}
FEIJAO = {"food": "feijão carioca cozido", "role": "carb", "step_g": 65, "min_g": 65, "max_g": 195}
BATATA = {"food": "batata inglesa cozida", "role": "carb", "step_g": 140, "min_g": 140, "max_g": 280}
BATATA_DOCE = {"food": "batata doce cozida", "role": "carb", "step_g": 50, "min_g": 100, "max_g": 200}
MACAXEIRA = {"food": "macaxeira cozida", "role": "carb", "step_g": 100, "min_g": 100, "max_g": 200}
BROCOLIS = {"food": "brócolis cozido", "role": "veg", "step_g": 30, "min_g": 60, "max_g": 150}
ABOBRINHA = {"food": "abobrinha cozida", "role": "veg", "step_g": 25, "min_g": 50, "max_g": 150}
VAGEM = {"food": "vagem cozida", "role": "veg", "step_g": 20, "min_g": 40, "max_g": 120}
AZEITE = {"food": "azeite", "role": "fat", "step_g": 10, "min_g": 0, "max_g": 10}
SALADA = {"food": "salada à vontade", "role": "free"}
PAO_FRANCES = {"food": "pão francês", "role": "carb", "step_g": 50, "min_g": 50, "max_g": 100}
PAO_FORMA = {"food": "pão de forma", "role": "carb", "step_g": 25, "min_g": 25, "max_g": 100}
CUSCUZ = {"food": "cuscuz de milho cozido", "role": "carb", "step_g": 80, "min_g": 80, "max_g": 160}
TAPIOCA = {"food": "tapioca", "role": "carb", "step_g": 20, "min_g": 40, "max_g": 80}
AVEIA = {"food": "aveia", "role": "carb", "step_g": 15, "min_g": 15, "max_g": 30}
OVO2 = {"food": "ovo de galinha inteiro cozido", "role": "protein", "step_g": 50, "min_g": 50, "max_g": 100}
MINAS = {"food": "queijo minas frescal", "role": "protein", "step_g": 30, "min_g": 30, "max_g": 90}
COTTAGE = {"food": "queijo cottage", "role": "protein", "step_g": 30, "min_g": 60, "max_g": 120}
IOGURTE = {"food": "iogurte natural", "role": "carb", "step_g": 170, "min_g": 170, "max_g": 170}
WHEY = {"food": "whey protein concentrado", "role": "protein", "step_g": 30, "min_g": 30, "max_g": 30}


def fruta(nome, g):
    return {"food": nome, "role": "fruit", "step_g": g, "min_g": g, "max_g": g}


ALMOCOS = [
    [frango(), ARROZ, FEIJAO, BROCOLIS, AZEITE, SALADA],
    [merluza(), BATATA, ABOBRINHA, AZEITE, SALADA],
    [patinho(), MACAXEIRA, VAGEM, AZEITE, SALADA],
]
JANTARES = [
    [patinho(), ARROZ, ABOBRINHA, AZEITE, SALADA],
    [frango(), BATATA_DOCE, VAGEM, AZEITE, SALADA],
    [merluza(), ARROZ, FEIJAO, BROCOLIS, AZEITE, SALADA],
]
CAFES = [
    [OVO2, PAO_FRANCES, fruta("laranja", 130)],
    [MINAS, CUSCUZ, fruta("melão", 100)],
    [COTTAGE, TAPIOCA, fruta("maçã", 130)],
]
LANCHES = [
    [WHEY, IOGURTE, fruta("banana nanica", 70)],
    [MINAS, PAO_FORMA, fruta("morango", 120)],
    [IOGURTE | {"role": "protein"}, AVEIA, fruta("pera", 130)],
]
CEIAS = [
    [IOGURTE | {"role": "protein"}, fruta("mamão papaia", 140)],
    [OVO2 | {"max_g": 50}, fruta("tangerina", 100)],
    [MINAS | {"max_g": 30}, fruta("abacaxi", 80)],
]


def meal(mid, kcal, prot, options):
    return {"id": mid, "target": {"kcal": kcal, "protein_g": prot}, "options": options}


def day_input(kcal, prot, meals, **extra):
    return {"day_target": {"kcal": kcal, "protein_g": prot, **extra}, "meals": meals}


def assert_well_formed(out, hm, cap=650):
    for day in out["days"]:
        eggs = 0
        for m in day["meals"]:
            assert m["kcal"] <= cap
            for it in m["items"]:
                if it.get("measure") == "à vontade":
                    continue
                assert "error" not in it, it
                if it["g"] > 0:
                    h = calculate_household_measure(it["id"], it["g"], hm)
                    assert h is not None and h.note is None, f"medida não inteira: {it}"
                    assert it["measure"]
                if it["id"] in EGG_IDS:
                    eggs += it["g"] / 50
        assert eggs <= 2
        if not day["ok"]:
            assert day["tip"]


# --- Casos por número de refeições ----------------------------------------

def test_two_meals(db):
    out = fit_day(db, day_input(1000, 95, [
        meal("almoco", 500, 47, ALMOCOS),
        meal("jantar", 500, 47, JANTARES),
    ]))
    assert len(out["days"]) == 3
    assert out["days_ok"] == 3
    assert_well_formed(out, load_household_measures())


def test_three_meals(db):
    out = fit_day(db, day_input(1350, 105, [
        meal("cafe", 350, 20, CAFES),
        meal("almoco", 500, 42, ALMOCOS),
        meal("jantar", 500, 42, JANTARES),
    ]))
    assert out["days_ok"] == 3
    assert_well_formed(out, load_household_measures())


def test_four_meals(db):
    out = fit_day(db, day_input(1550, 115, [
        meal("cafe", 350, 20, CAFES),
        meal("almoco", 500, 40, ALMOCOS),
        meal("lanche", 200, 15, LANCHES),
        meal("jantar", 500, 40, JANTARES),
    ]))
    assert out["days_ok"] == 3
    assert_well_formed(out, load_household_measures())


def test_five_meals_with_ok_days_and_small_output(db):
    args = day_input(1700, 125, [
        meal("cafe", 350, 20, CAFES),
        meal("almoco", 480, 40, ALMOCOS),
        meal("lanche", 220, 15, LANCHES),
        meal("jantar", 480, 40, JANTARES),
        meal("ceia", 170, 8, CEIAS),
    ])
    t0 = time.perf_counter()
    out = fit_day(db, args)
    assert time.perf_counter() - t0 < 2.0
    assert out["days_ok"] == 3
    assert_well_formed(out, load_household_measures())
    size = len(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode())
    assert size <= 30 * 1024
    # Totais do dia batem com a soma das refeições.
    for day in out["days"]:
        assert day["kcal"] == pytest.approx(sum(m["kcal"] for m in day["meals"]), abs=3)
        assert [m["id"] for m in day["meals"]] == ["cafe", "almoco", "lanche", "jantar", "ceia"]


def test_day_n_uses_option_n(db):
    out = fit_day(db, day_input(1000, 95, [
        meal("almoco", 500, 47, ALMOCOS),
        meal("jantar", 500, 47, JANTARES),
    ]))
    for n, day in enumerate(out["days"]):
        foods = [i["food"] for i in day["meals"][0]["items"]]
        assert foods == [i["food"] for i in ALMOCOS[n]]


def test_free_items_have_no_grams(db):
    out = fit_day(db, day_input(1000, 95, [meal("almoco", 500, 47, ALMOCOS), meal("jantar", 500, 47, JANTARES)]))
    salad = [i for i in out["days"][0]["meals"][0]["items"] if i["food"] == "salada à vontade"]
    assert salad == [{"food": "salada à vontade", "measure": "à vontade"}]


# --- Caneta (tabela G: 15 kcal/kg, proteína 2 g/kg) -------------------------

def test_glp1_pen_protein_minimum_respected(db):
    # 80 kg com caneta: 1200 kcal e 160 g de proteína; proteína do almoço e jantar com mínimo de 100 g.
    almocos = [[frango(100), ARROZ, BROCOLIS, SALADA], [merluza(100), BATATA, ABOBRINHA, SALADA], [frango(100), MACAXEIRA, VAGEM, SALADA]]
    jantares = [[merluza(100), ARROZ, ABOBRINHA, SALADA], [frango(100), BATATA_DOCE, VAGEM, SALADA], [merluza(100), ARROZ, BROCOLIS, SALADA]]
    out = fit_day(db, day_input(1200, 160, [
        meal("cafe", 260, 25, [[WHEY, IOGURTE, fruta("morango", 120)], [OVO2, COTTAGE, fruta("laranja", 130)], [WHEY, IOGURTE, fruta("maçã", 130)]]),
        meal("almoco", 420, 62, almocos),
        meal("lanche", 100, 10, [[COTTAGE, fruta("tangerina", 100)], [IOGURTE | {"role": "protein"}], [COTTAGE, fruta("morango", 120)]]),
        meal("jantar", 420, 62, jantares),
    ]))
    assert_well_formed(out, load_household_measures())
    assert out["days_ok"] >= 2
    for day in out["days"]:
        for m in day["meals"]:
            if m["id"] in ("almoco", "jantar"):
                prot = [i for i in m["items"] if i["food"] in ("peito de frango grelhado", "merluza assada")]
                assert prot and prot[0]["g"] >= 100


# --- Reserva do doce ---------------------------------------------------------

def test_sweet_reserve_counts_in_day_totals(db):
    meals = [
        meal("cafe", 350, 20, CAFES),
        meal("almoco", 480, 42, ALMOCOS),
        meal("jantar", 480, 42, JANTARES),
    ]
    reserve = {"kcal": 80, "carb_g": 10, "fat_g": 4.4}
    out = fit_day(db, day_input(1390, 105, meals, sweet_reserve=reserve))
    for day in out["days"]:
        foods_kcal = sum(m["kcal"] for m in day["meals"])
        foods_carb = sum(m["carb_g"] for m in day["meals"])
        assert day["sweet_reserve_kcal"] == 80
        assert day["kcal"] == pytest.approx(foods_kcal + 80, abs=3)
        assert day["carb_g"] == pytest.approx(foods_carb + 10, abs=1)
        # A comida fecha a meta descontada a reserva.
        assert abs(day["kcal"] - 1390) <= 0.05 * 1390
    assert out["days_ok"] == 3


# --- Dia inviável e dicas -------------------------------------------------

def test_infeasible_protein_gives_tip(db):
    # Meta de proteína impossível só com café e frutas.
    out = fit_day(db, day_input(900, 150, [
        meal("cafe", 450, 20, [[MINAS, PAO_FRANCES, fruta("laranja", 130)]]),
        meal("lanche", 450, 20, [[IOGURTE, AVEIA, fruta("banana nanica", 70)]]),
    ]))
    day = out["days"][0]
    assert day["ok"] is False
    assert "falta proteína" in day["tip"]
    assert day["round"] == 2  # tentou a segunda rodada automática


def test_too_much_protein_gives_tip(db):
    out = fit_day(db, day_input(900, 40, [
        meal("almoco", 450, 20, [[patinho(200) | {"max_g": 200}, ARROZ, SALADA]]),
        meal("jantar", 450, 20, [[frango(200) | {"max_g": 200}, ARROZ, SALADA]]),
    ]))
    day = out["days"][0]
    assert day["ok"] is False
    assert "proteína acima" in day["tip"]


def test_missing_carb_gives_carb_tip(db):
    out = fit_day(db, day_input(1500, 80, [
        meal("cafe", 500, 20, [[OVO2 | {"max_g": 50}, fruta("laranja", 130)]]),
        meal("almoco", 500, 30, [[frango(), BROCOLIS, ARROZ | {"max_g": 75}, SALADA]]),
    ]))
    day = out["days"][0]
    assert day["ok"] is False
    assert "falta carboidrato" in day["tip"]
    assert "arroz cozido" in day["tip"] or "laranja" in day["tip"]


def test_second_round_can_exceed_max(db):
    # Arroz limitado a 75 g não fecha as calorias; a segunda rodada dá margem e marca above_max.
    out = fit_day(db, day_input(560, 60, [
        meal("almoco", 280, 30, [[frango() | {"max_g": 100}, ARROZ | {"max_g": 75}, SALADA]]),
        meal("jantar", 280, 30, [[frango() | {"max_g": 100}, ARROZ | {"max_g": 75}, SALADA]]),
    ]))
    day = out["days"][0]
    assert day["round"] == 2
    flagged = [i for m in day["meals"] for i in m["items"] if i.get("above_max")]
    assert flagged and all(i["food"] == "arroz cozido" for i in flagged)


def test_egg_limit_per_day(db):
    # Sem o limite, a proteína pediria 4 ovos (2 em cada refeição).
    ovo = OVO2 | {"min_g": 0}
    out = fit_day(db, day_input(700, 40, [
        meal("cafe", 350, 20, [[ovo, PAO_FRANCES, fruta("laranja", 130)]]),
        meal("lanche", 350, 20, [[ovo, PAO_FRANCES, fruta("laranja", 130)]]),
    ]))
    day = out["days"][0]
    eggs = sum(i["g"] / 50 for m in day["meals"] for i in m["items"] if i.get("id") in EGG_IDS)
    assert eggs <= 2
    assert "eggs_over_limit" not in day


def test_egg_limit_reported_when_choice_forces_more(db):
    # Três refeições com ovo obrigatório: a escolha não respeita o limite; a saída avisa.
    out = fit_day(db, day_input(900, 45, [
        meal("cafe", 300, 15, [[OVO2, PAO_FRANCES]]),
        meal("lanche", 300, 15, [[OVO2, PAO_FRANCES]]),
        meal("ceia", 300, 15, [[OVO2, PAO_FRANCES]]),
    ]))
    day = out["days"][0]
    eggs = sum(i["g"] / 50 for m in day["meals"] for i in m["items"] if i.get("id") in EGG_IDS)
    assert day["eggs_over_limit"] == eggs > 2


def test_meal_cap_respected(db):
    out = fit_day(db, day_input(1500, 100, [
        meal("almoco", 750, 50, [[frango(), ARROZ | {"max_g": 300}, FEIJAO, AZEITE, SALADA]]),
        meal("jantar", 750, 50, [[merluza(), ARROZ | {"max_g": 300}, FEIJAO, AZEITE, SALADA]]),
    ]))
    for m in out["days"][0]["meals"]:
        assert m["kcal"] <= 650


def test_unknown_food_is_reported(db):
    out = fit_day(db, day_input(500, 40, [
        meal("almoco", 500, 40, [[frango(), {"food": "xyzabc inexistente", "role": "carb"}, ARROZ, SALADA]]),
    ]))
    assert any("xyzabc" in w for w in out["warnings"])
    items = out["days"][0]["meals"][0]["items"]
    assert {"food": "xyzabc inexistente", "error": "não encontrado"} in items


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"day_target": {"kcal": 1000}, "meals": []},
        {"day_target": {"kcal": 1000, "protein_g": 80}, "meals": []},
        {"day_target": {"kcal": 1000, "protein_g": 80}, "meals": [{"id": "x", "target": {"kcal": 500}, "options": [[{"food": "arroz", "role": "xpto"}]]}]},
        {"day_target": {"kcal": 1000, "protein_g": 80}, "meals": [{"id": "x", "target": {"kcal": 500}, "options": [[], [], [], []]}]},
    ],
)
def test_invalid_input(db, args):
    with pytest.raises(FitDayError):
        fit_day(db, args)


# --- Cadastro de alimentos, medidas e aliases -------------------------------

@pytest.mark.parametrize(
    "name,food_id",
    [
        ("macaxeira cozida", 129),
        ("tilápia grelhada", 301),
        ("tilapia grelhada", 301),
        ("queijo cottage", 100200),
        ("leite integral", 458),
        ("castanha do pará", 589),
        ("castanha-do-pará", 589),
        ("requeijão", 468),
        ("vagem cozida", 162),
    ],
)
def test_new_aliases(db, name, food_id):
    assert resolve_food(db, name)[0] == food_id


def test_new_foods_values(db):
    _, _, leite, _, _ = resolve_food(db, "leite integral")
    assert (leite.kcal, leite.protein_g, leite.carbs_g, leite.fat_g) == (61.0, 3.2, 4.8, 3.3)
    _, desc, cottage, _, _ = resolve_food(db, "queijo cottage")
    assert "cottage" in desc.lower()
    assert (cottage.kcal, cottage.protein_g) == (98.0, 11.1)


@pytest.mark.parametrize(
    "food_id,grams,text",
    [
        (458, 200, (1, "copo de 200 ml")),
        (468, 30, (1, "colher de sopa")),
        (589, 10, (2, "unidades")),
        (100200, 60, (2, "colheres de sopa")),
        (109, 50, (2, "colheres de sopa")),
        (112, 25, (1, "colher de sopa")),
    ],
)
def test_new_household_measures(food_id, grams, text):
    h = calculate_household_measure(food_id, grams, load_household_measures())
    assert (h.quantity, h.unit) == text and h.note is None


def test_vegetables_no_longer_measured_as_dose():
    # Antes, entradas de whey sem o deslocamento de 100000 colidiam com a TACO (109 cenoura, 112 chuchu).
    hm = load_household_measures()
    for fid in range(104, 118):
        assert hm.get(fid, {}).get("unit") != "dose"


# --- Regressão: 18 pessoas do teste dos prompts novos (anonimizadas) --------

def test_regression_18_people(db):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    people = data["pessoas"]
    assert len(people) == 18
    hm = load_household_measures()
    days = ok = 0
    for p in people:
        t0 = time.perf_counter()
        out = fit_day(db, p["input"])
        assert time.perf_counter() - t0 < 2.0, p["pessoa"]
        assert len(json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode()) <= 30 * 1024
        assert "warnings" not in out, (p["pessoa"], out.get("warnings"))
        assert_well_formed(out, hm)
        days += len(out["days"])
        ok += out["days_ok"]
    assert days == 54
    # Critério de aceite: pelo menos 43 de 54 dias na régua (kcal ±5%, proteína 0 a +10%).
    # Resultado no PR: 46/54 (protótipo validado: 45/54).
    assert ok >= 43


# --- Margem de proteína para a tela (arredondamento para baixo) ------------

def _protein_on_screen(day):
    # O app mostra a proteína de cada refeição arredondada para baixo.
    return sum(math.floor(m["protein_g"]) for m in day["meals"])


def test_protein_aim_keeps_screen_total_at_target(db):
    data = json.loads(FIXTURE.read_text())
    ok_days = below = 0
    for person in data["pessoas"]:
        out = fit_day(db, person["input"])
        target = person["input"]["day_target"]["protein_g"]
        for day in out["days"]:
            if day["ok"]:
                ok_days += 1
                below += _protein_on_screen(day) < target
    assert ok_days >= 43
    # Sem a margem eram 15 dias "ok" abaixo da meta na tela; com ela, no máximo 2.
    assert below <= 2


def test_protein_aim_can_be_disabled(db):
    data = json.loads(FIXTURE.read_text())
    inp = json.loads(json.dumps(data["pessoas"][0]["input"]))
    inp["day_target"]["tolerance"] = {"protein_aim_g_per_meal": 0}
    out = fit_day(db, inp)
    assert len(out["days"]) == 3


# --- Limites padrão por alimento (entrada curta) ----------------------------

def _short_input(inp):
    # O que o prompt curto manda: só food e role, com as exceções que continuam
    # na chamada (mínimo de caneta, máximo de ovo/whey, pão de forma 50 g).
    inp = json.loads(json.dumps(inp))
    for meal in inp["meals"]:
        for opt in meal["options"]:
            for it in opt:
                food = str(it["food"]).lower()
                if it.get("min_g") is not None and it.get("max_g") is None:
                    continue
                if "ovo" in food or "whey" in food:
                    it.pop("step_g", None)
                    it.pop("min_g", None)
                    continue
                if food.startswith("pão de forma") and it.get("min_g") == 50:
                    it.pop("step_g", None)
                    it.pop("max_g", None)
                    continue
                if it.get("role") == "protein" and it.get("min_g") == 100 and food in ("atum em conserva", "peito de frango desfiado"):
                    it.pop("step_g", None)
                    continue
                for key in ("step_g", "min_g", "max_g"):
                    it.pop(key, None)
    return inp


def test_short_input_gives_same_portions_as_full_input(db):
    data = json.loads(FIXTURE.read_text())
    for person in data["pessoas"]:
        full = fit_day(db, person["input"])
        short = fit_day(db, _short_input(person["input"]))
        for d_full, d_short in zip(full["days"], short["days"]):
            assert d_full["ok"] == d_short["ok"]
            grams_full = [(it["food"], it.get("g")) for m in d_full["meals"] for it in m["items"]]
            grams_short = [(it["food"], it.get("g")) for m in d_short["meals"] for it in m["items"]]
            assert grams_full == grams_short, person["pessoa"]


def test_item_limits_override_defaults(db):
    out = fit_day(db, day_input(1000, 95, [
        meal("almoco", 500, 47, [[{"food": "peito de frango grelhado", "role": "protein"},
                                  {"food": "arroz cozido", "role": "carb", "max_g": 50},
                                  {"food": "salada", "role": "free"}]] * 3),
        meal("jantar", 500, 47, JANTARES),
    ]))
    for day in out["days"]:
        arroz = [it for it in day["meals"][0]["items"] if it["food"] == "arroz cozido"][0]
        assert arroz["g"] <= 50


def test_food_outside_table_uses_role_measure(db):
    # Carne fora da tabela (ex.: fraldinha) não pode sair em gramas quebradas.
    opts = [[{"food": "fraldinha grelhada", "role": "protein"},
             {"food": "arroz cozido", "role": "carb"},
             {"food": "salada", "role": "free"}]] * 3
    out = fit_day(db, day_input(1000, 95, [meal("almoco", 500, 47, opts), meal("jantar", 500, 47, JANTARES)]))
    for day in out["days"]:
        carne = [it for it in day["meals"][0]["items"] if it["food"] == "fraldinha grelhada"][0]
        assert carne["g"] % 50 == 0 and carne["g"] >= 100


# --- Dica nunca manda passar do máximo da tabela ------------------------------

def test_dica_troca_proteina_fraca_em_vez_de_aumentar_maximo(db):
    """Plano de 2 refeições com tofu: a dica pede troca, não porção maior."""
    it = lambda f, r: {"food": f, "role": r}
    almoco = [it("tofu", "protein"), it("batata inglesa cozida", "carb"), it("lentilha cozida", "carb"),
              it("brócolis cozido", "veg"), it("azeite", "fat")]
    jantar = [it("tofu", "protein"), it("arroz integral cozido", "carb"), it("brócolis cozido", "veg")]
    out = fit_day(db, day_input(1235, 130, [
        meal("almoco", 617, 65, [almoco, almoco, almoco]),
        meal("jantar", 617, 65, [jantar, jantar, jantar]),
    ]))
    tips = [d.get("tip") or "" for d in out["days"]]
    assert all(not d["ok"] for d in out["days"])
    assert all("aumente o máximo" not in t for t in tips)
    assert any("troque tofu" in t for t in tips)
    for d in out["days"]:
        for m in d["meals"]:
            for i in m["items"]:
                if i["food"].lower().startswith("tofu"):
                    assert i["g"] <= 300
