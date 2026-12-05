#!/usr/bin/env python3
"""MCP server for TACO nutritional database."""

import json
import os
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from .db import TacoDB
from .schemas import (
    CalculateMacrosInput,
    CalculateMealMacrosInput,
    GetFoodInput,
    MealItemInput,
    SearchFoodInput,
    SearchFoodOutput,
)

# Find database path - check multiple locations
def find_db_path() -> Path:
    """Find database path, checking multiple locations."""
    # Try installed package first (when installed via pip)
    candidates = [
        Path(__file__).parent / "data" / "taco.sqlite",  # Installed package
        Path(__file__).parent.parent.parent / "data" / "processed" / "taco.sqlite",  # Dev
        Path.cwd() / "data" / "processed" / "taco.sqlite",  # CWD
        Path.home() / ".local" / "share" / "taco-mcp" / "taco.sqlite",  # User data
    ]
    for path in candidates:
        if path.exists():
            return path
    # Return first candidate even if not exists (for error message)
    return candidates[0]

DB_PATH = find_db_path()
DATABASE_URL = os.getenv("DATABASE_URL")

# Initialize database
db = TacoDB(db_path=DB_PATH, database_url=DATABASE_URL)

# Create MCP server
app = Server("taco-mcp")

READ_ONLY_TOOL_NAMES = frozenset({
    "search_food",
    "get_food",
    "calculate_macros",
    "calculate_meal_macros",
    "fit_meals",
    "fit_day",
})
CUSTOM_TOOL_NAMES = frozenset({
    "add_custom_food",
    "list_custom_foods",
    "delete_custom_food",
})


def is_read_only_mode() -> bool:
    """Return whether the server should expose only official read-only tools."""
    env_val = os.getenv("TACO_MCP_READ_ONLY")
    if env_val is not None:
        return env_val.lower() in {"1", "true", "yes", "on"}
    return False


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    tools = [
        Tool(
            name="search_food",
            description="Search for foods in the TACO database by name. Returns multiple candidates with macros per 100g. Includes both official TACO foods and custom foods.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Food name to search for (Portuguese)"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 20
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="get_food",
            description="Get detailed information about a specific food by ID. Works for both TACO and custom foods.",
            inputSchema={
                "type": "object",
                "properties": {
                    "food_id": {
                        "type": "integer",
                        "description": "Food ID"
                    }
                },
                "required": ["food_id"]
            }
        ),
        Tool(
            name="calculate_macros",
            description="Calculate macros for a specific food and gram amount. Works for both TACO and custom foods.",
            inputSchema={
                "type": "object",
                "properties": {
                    "food_id": {
                        "type": "integer",
                        "description": "Food ID"
                    },
                    "grams": {
                        "type": "number",
                        "description": "Amount in grams",
                        "minimum": 0,
                        "maximum": 10000
                    }
                },
                "required": ["food_id", "grams"]
            }
        ),
        Tool(
            name="calculate_meal_macros",
            description="Calculate total macros for a meal with multiple food items.",
            inputSchema={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "description": "List of food items with amounts",
                        "items": {
                            "type": "object",
                            "properties": {
                                "food_id": {
                                    "type": "integer",
                                    "description": "Food ID"
                                },
                                "grams": {
                                    "type": "number",
                                    "description": "Amount in grams",
                                    "minimum": 0
                                }
                            },
                            "required": ["food_id", "grams"]
                        }
                    }
                },
                "required": ["items"]
            }
        ),
        Tool(
            name="fit_meals",
            description=(
                "Ajusta e calcula deterministicamente as porções (em gramas) e medidas caseiras de cada alimento "
                "para uma ou várias refeições/opções em lote, atingindo as metas de calorias e macronutrientes. "
                "O agente de IA deve apenas escolher os alimentos e seus papéis (roles), chamar fit_meals UMA única vez "
                "com todas as opções desejadas no lote, e usar diretamente os totais e porções devolvidos, SEM recalcular "
                "ou fazer laços iterativos de ajuste. "
                "O agente deve conferir o campo 'exact_match' em cada item retornado e, caso seja false (por exemplo, "
                "quando a espécie ou o estado de preparo diferir do pedido), trocar o alimento ou consultar o usuário "
                "usando as opções sugeridas em 'alternatives'."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "substitutions": {
                        "type": "boolean",
                        "description": "Quando true, calcula e devolve lista de alimentos substitutos equivalentes para cada item.",
                        "default": False,
                    },
                    "exclude_tags": {
                        "type": "array",
                        "description": "Restrições alimentares a excluir dos substitutos (ex.: ['lactose', 'gluten', 'ovo', 'carne', 'peixe']).",
                        "items": {"type": "string"},
                    },
                    "meals": {
                        "type": "array",
                        "description": "Lista de opções de refeições a serem ajustadas de forma independente (1 a 30 opções).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {
                                    "type": "string",
                                    "description": "Identificador único da refeição ou opção (ex.: 'cafe_opcao_1', 'almoco_opcao_1')"
                                },
                                "substitutions": {
                                    "type": "boolean",
                                    "description": "Habilita ou desabilita substituições para esta opção específica."
                                },
                                "exclude_tags": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Restrições alimentares específicas para esta opção."
                                },
                                "target": {
                                    "type": "object",
                                    "description": "Meta nutricional da refeição",
                                    "properties": {
                                        "kcal": {"type": "number", "description": "Calorias alvo (kcal)", "minimum": 0},
                                        "protein_g": {"type": "number", "description": "Proteína alvo em gramas", "minimum": 0},
                                        "carb_g": {"type": "number", "description": "Carboidrato alvo em gramas", "minimum": 0},
                                        "fat_g": {"type": "number", "description": "Gordura alvo em gramas", "minimum": 0}
                                    },
                                    "required": ["kcal", "protein_g", "carb_g", "fat_g"]
                                },
                                "tolerance": {
                                    "type": "object",
                                    "description": "Tolerância permitida em relação à meta (opcional, padrão: kcal ±10%, proteína ±5g, carboidrato ±8g, gordura ±4g)",
                                    "properties": {
                                        "kcal_pct": {"type": "number", "description": "Tolerância de calorias em % (padrão 10)", "default": 10},
                                        "protein_g": {"type": "number", "description": "Tolerância de proteína em g (padrão 5)", "default": 5},
                                        "carb_g": {"type": "number", "description": "Tolerância de carboidrato em g (padrão 8)", "default": 8},
                                        "fat_g": {"type": "number", "description": "Tolerância de gordura em g (padrão 4)", "default": 4}
                                    }
                                },
                                "items": {
                                    "type": "array",
                                    "description": "Alimentos que compõem a refeição",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "food": {
                                                "description": "ID numérico ou nome do alimento na TACO",
                                                "oneOf": [{"type": "string"}, {"type": "integer"}]
                                            },
                                            "role": {
                                                "type": "string",
                                                "description": "Papel nutricional: protein, carb, veg, fruit, fat, free (à vontade)",
                                                "enum": ["protein", "carb", "veg", "fruit", "fat", "free"]
                                            },
                                            "min_g": {"type": "number", "description": "Quantidade mínima em gramas (opcional)"},
                                            "max_g": {"type": "number", "description": "Quantidade máxima em gramas (opcional)"},
                                            "step_g": {"type": "number", "description": "Passo de ajuste em gramas (opcional)"},
                                            "substitutions": {"type": "boolean", "description": "Habilita ou desabilita substituições para este item."},
                                            "exclude_tags": {"type": "array", "items": {"type": "string"}, "description": "Restrições específicas para este item."},
                                            "group": {"type": "string", "description": "Grupo de substituição forçado (ex.: 'carb_cafe', 'prot_prato')."}
                                        },
                                        "required": ["food", "role"]
                                    }
                                }
                            },
                            "required": ["id", "target", "items"]
                        }
                    }
                },
                "required": ["meals"]
            }
        ),
        Tool(
            name="fit_day",
            description=(
                "Calcula as porções do DIA inteiro em medidas caseiras inteiras, fechando calorias e proteína do dia "
                "(não de cada refeição sozinha). Dia N = opção N de cada refeição (até 3 dias). Faça UMA chamada com "
                "todas as refeições e as 3 opções de cada uma, com itens {food, role}. step_g, min_g e max_g são "
                "opcionais: os que faltarem vêm da tabela de medidas da ferramenta (mande só as exceções, como o "
                "mínimo de 100 g da proteína de quem usa caneta). A ferramenta prefere cada refeição perto da sua meta de referência, carboidrato parecido "
                "entre os dias e nenhuma refeição acima do teto (650 kcal), e faz sozinha uma segunda rodada com margem "
                "extra quando o dia não fecha. Use os gramas, medidas e totais devolvidos, sem recalcular. Dia com "
                "ok=false traz 'tip' com o alimento a trocar; numa segunda chamada, troque só esse alimento."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "day_target": {
                        "type": "object",
                        "description": "Meta do dia",
                        "properties": {
                            "kcal": {"type": "number", "description": "Calorias do dia (inclui a reserva do doce)", "minimum": 1},
                            "protein_g": {"type": "number", "description": "Proteína do dia (g)", "minimum": 0},
                            "sweet_reserve": {
                                "type": "object",
                                "description": "Reserva do doce (não vira alimento; entra nos totais do dia)",
                                "properties": {
                                    "kcal": {"type": "number", "minimum": 0},
                                    "carb_g": {"type": "number", "minimum": 0},
                                    "fat_g": {"type": "number", "minimum": 0}
                                }
                            },
                            "tolerance": {
                                "type": "object",
                                "description": "Régua do dia (padrão: kcal ±5%, proteína de 0 a +10%)",
                                "properties": {
                                    "kcal_pct": {"type": "number", "default": 5},
                                    "protein_min_pct": {"type": "number", "default": 0},
                                    "protein_max_pct": {"type": "number", "default": 10}
                                }
                            }
                        },
                        "required": ["kcal", "protein_g"]
                    },
                    "meal_kcal_cap": {"type": "number", "description": "Teto de kcal por refeição (padrão 650)", "default": 650},
                    "max_eggs_per_day": {"type": "integer", "description": "Máximo de ovos inteiros por dia (padrão 2)", "default": 2},
                    "meals": {
                        "type": "array",
                        "description": "Refeições do dia, na ordem (café, almoço, lanche, jantar, ceia)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "cafe, almoco, lanche, jantar ou ceia"},
                                "target": {
                                    "type": "object",
                                    "description": "Meta de referência da refeição (da distribuição)",
                                    "properties": {
                                        "kcal": {"type": "number", "minimum": 1},
                                        "protein_g": {"type": "number", "minimum": 0},
                                        "carb_g": {"type": "number", "minimum": 0},
                                        "fat_g": {"type": "number", "minimum": 0}
                                    },
                                    "required": ["kcal"]
                                },
                                "kcal_cap": {"type": "number", "description": "Teto desta refeição (padrão: meal_kcal_cap)"},
                                "options": {
                                    "type": "array",
                                    "description": "Até 3 opções; cada opção é a lista de itens. Opção N vai para o dia N.",
                                    "items": {
                                        "type": "array",
                                        "items": {
                                    "type": "object",
                                    "properties": {
                                        "food": {
                                            "description": "Nome ou ID do alimento na TACO",
                                            "oneOf": [{"type": "string"}, {"type": "integer"}]
                                        },
                                        "role": {
                                            "type": "string",
                                            "enum": ["protein", "carb", "veg", "fruit", "fat", "free"]
                                        },
                                        "step_g": {"type": "number", "description": "Peso de 1 medida caseira (g)"},
                                        "min_g": {"type": "number", "description": "Porção mínima (g)"},
                                        "max_g": {"type": "number", "description": "Porção máxima (g)"}
                                    },
                                    "required": ["food", "role"]
                                }
                                    }
                                }
                            },
                            "required": ["id", "target", "options"]
                        }
                    }
                },
                "required": ["day_target", "meals"]
            }
        ),
        Tool(
            name="add_custom_food",
            description="Add a custom food to the database (e.g., supplements, branded products, homemade recipes). Returns the new food ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the food (e.g., 'Whey Protein Isolado', 'Pão de Queijo Caseiro')"
                    },
                    "kcal_per_100g": {
                        "type": "number",
                        "description": "Calories per 100g",
                        "minimum": 0
                    },
                    "protein_g_per_100g": {
                        "type": "number",
                        "description": "Protein in grams per 100g",
                        "default": 0
                    },
                    "fat_g_per_100g": {
                        "type": "number",
                        "description": "Fat in grams per 100g",
                        "default": 0
                    },
                    "carbs_g_per_100g": {
                        "type": "number",
                        "description": "Carbohydrates in grams per 100g",
                        "default": 0
                    },
                    "fiber_g_per_100g": {
                        "type": "number",
                        "description": "Fiber in grams per 100g",
                        "default": 0
                    },
                    "sodium_mg_per_100g": {
                        "type": "number",
                        "description": "Sodium in mg per 100g",
                        "default": 0
                    },
                    "category": {
                        "type": "string",
                        "description": "Category (default: 'Custom')",
                        "default": "Custom"
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional notes (brand, recipe source, etc.)",
                        "default": ""
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags alimentares/nutricionais opcionais (ex.: ['lactose', 'gluten'])",
                        "default": []
                    }
                },
                "required": ["name", "kcal_per_100g"]
            }
        ),
        Tool(
            name="list_custom_foods",
            description="List all custom foods added to the database.",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 100
                    }
                }
            }
        ),
        Tool(
            name="delete_custom_food",
            description="Delete a custom food by ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "food_id": {
                        "type": "integer",
                        "description": "Custom food ID to delete"
                    }
                },
                "required": ["food_id"]
            }
        )
    ]
    if is_read_only_mode():
        return [tool for tool in tools if tool.name in READ_ONLY_TOOL_NAMES]
    return tools


CUSTOM_FOOD_ID_OFFSET = 100000  # Custom foods start at this ID

@app.call_tool()
async def call_tool(name: str, arguments: Any) -> list[TextContent]:
    """Handle tool calls."""

    if is_read_only_mode() and name in CUSTOM_TOOL_NAMES:
        return [TextContent(
            type="text",
            text=json.dumps({
                "error": f"Tool '{name}' is disabled in read-only mode"
            }, indent=2)
        )]

    if name == "search_food":
        args = SearchFoodInput(**arguments)
        taco_results = db.search_food(args.query, args.limit)
        custom_results = db.search_custom_foods(
            args.query,
            args.limit,
            id_offset=CUSTOM_FOOD_ID_OFFSET,
        )

        # Combine results
        all_results = taco_results.results + custom_results
        # Limit to requested amount
        all_results = all_results[:args.limit]
        
        result = SearchFoodOutput(
            query=args.query,
            normalized_query=taco_results.normalized_query,
            results=all_results
        )
        return [TextContent(
            type="text",
            text=result.model_dump_json(indent=2)
        )]
    
    elif name == "get_food":
        args = GetFoodInput(**arguments)
        food_id = args.food_id
        
        # Check if it's a custom food ID (>= offset)
        if food_id >= CUSTOM_FOOD_ID_OFFSET:
            result = db.get_custom_food(food_id - CUSTOM_FOOD_ID_OFFSET)
            if result:
                # Adjust ID in response
                result.food_id = food_id
        else:
            # Try TACO first
            result = db.get_food(food_id)
            if result is None:
                # Check if there's a custom food with this ID (legacy)
                result = db.get_custom_food(food_id)
        
        if result is None:
            return [TextContent(
                type="text",
                text=json.dumps({"error": f"Food ID {food_id} not found"}, indent=2)
            )]
        return [TextContent(
            type="text",
            text=result.model_dump_json(indent=2)
        )]
    
    elif name == "calculate_macros":
        args = CalculateMacrosInput(**arguments)
        food_id = args.food_id
        
        # Check if it's a custom food
        if food_id >= CUSTOM_FOOD_ID_OFFSET:
            custom_id = food_id - CUSTOM_FOOD_ID_OFFSET
            custom = db.get_custom_food(custom_id)
            if custom:
                from .schemas import CalculatedMacros, CalculateMacrosOutput
                from .normalize import round_macro
                per_100g = custom.per_100g
                factor = args.grams / 100.0
                
                def calc(val):
                    return round_macro(val * factor, decimals=2) if val is not None else None
                
                macros = CalculatedMacros(
                    kcal=calc(per_100g.kcal),
                    protein_g=calc(per_100g.protein_g),
                    carbs_g=calc(per_100g.carbs_g),
                    fat_g=calc(per_100g.fat_g),
                    fiber_g=calc(per_100g.fiber_g),
                    sodium_mg=calc(per_100g.sodium_mg)
                )
                
                result = CalculateMacrosOutput(
                    food_id=food_id,
                    description=custom.description,
                    grams=args.grams,
                    macros=macros
                )
            else:
                result = None
        else:
            # Try TACO
            result = db.calculate_macros(food_id, args.grams)
            if result is None:
                # Try custom food (legacy)
                custom = db.get_custom_food(food_id)
                if custom:
                    from .schemas import CalculatedMacros, CalculateMacrosOutput
                    from .normalize import round_macro
                    per_100g = custom.per_100g
                    factor = args.grams / 100.0
                    
                    def calc(val):
                        return round_macro(val * factor, decimals=2) if val is not None else None
                    
                    macros = CalculatedMacros(
                        kcal=calc(per_100g.kcal),
                        protein_g=calc(per_100g.protein_g),
                        carbs_g=calc(per_100g.carbs_g),
                        fat_g=calc(per_100g.fat_g),
                        fiber_g=calc(per_100g.fiber_g),
                        sodium_mg=calc(per_100g.sodium_mg)
                    )
                    
                    result = CalculateMacrosOutput(
                        food_id=food_id,
                        description=custom.description,
                        grams=args.grams,
                        macros=macros
                    )
        
        if result is None:
            return [TextContent(
                type="text",
                text=json.dumps({"error": f"Food ID {food_id} not found"}, indent=2)
            )]
        return [TextContent(
            type="text",
            text=result.model_dump_json(indent=2)
        )]
    
    elif name == "calculate_meal_macros":
        raw_items = arguments.get("items", [])
        items = [MealItemInput(food_id=item["food_id"], grams=item["grams"]) for item in raw_items]
        result = db.calculate_meal_macros(items)
        return [TextContent(
            type="text",
            text=result.model_dump_json(indent=2)
        )]
    
    elif name == "fit_meals":
        from .fit_meals import fit_meals as run_fit_meals
        result = run_fit_meals(db, arguments)
        return [TextContent(
            type="text",
            text=result.model_dump_json(exclude_none=True)
        )]
    
    elif name == "fit_day":
        from .fit_day import FitDayError, fit_day as run_fit_day
        try:
            result = run_fit_day(db, arguments)
        except FitDayError as exc:
            result = {"error": str(exc)}
        return [TextContent(
            type="text",
            text=json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        )]

    elif name == "add_custom_food":
        tags = arguments.get("tags", [])
        raw_id = db.add_custom_food(
            name=arguments["name"],
            kcal_per_100g=arguments["kcal_per_100g"],
            protein_g_per_100g=arguments.get("protein_g_per_100g", 0),
            fat_g_per_100g=arguments.get("fat_g_per_100g", 0),
            carbs_g_per_100g=arguments.get("carbs_g_per_100g", 0),
            fiber_g_per_100g=arguments.get("fiber_g_per_100g", 0),
            sodium_mg_per_100g=arguments.get("sodium_mg_per_100g", 0),
            category=arguments.get("category", "Custom"),
            notes=arguments.get("notes", ""),
            tags=tags,
        )
        # Return ID with offset to distinguish from TACO foods
        food_id = raw_id + CUSTOM_FOOD_ID_OFFSET
        return [TextContent(
            type="text",
            text=json.dumps({
                "success": True,
                "food_id": food_id,
                "name": arguments["name"],
                "tags": tags,
                "message": f"Custom food '{arguments['name']}' added with ID {food_id}"
            }, indent=2)
        )]
    
    elif name == "list_custom_foods":
        limit = arguments.get("limit", 50)
        foods = db.list_custom_foods(limit)
        # Add offset to IDs
        for food in foods:
            food['id'] = food['id'] + CUSTOM_FOOD_ID_OFFSET
        return [TextContent(
            type="text",
            text=json.dumps({
                "count": len(foods),
                "foods": foods
            }, indent=2)
        )]
    
    elif name == "delete_custom_food":
        food_id = arguments["food_id"]
        # Convert to raw ID
        if food_id >= CUSTOM_FOOD_ID_OFFSET:
            food_id = food_id - CUSTOM_FOOD_ID_OFFSET
        deleted = db.delete_custom_food(food_id)
        if deleted:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "success": True,
                    "message": f"Custom food ID {arguments['food_id']} deleted"
                }, indent=2)
            )]
        else:
            return [TextContent(
                type="text",
                text=json.dumps({
                    "error": f"Custom food ID {arguments['food_id']} not found"
                }, indent=2)
            )]
    
    else:
        return [TextContent(
            type="text",
            text=json.dumps({"error": f"Unknown tool: {name}"}, indent=2)
        )]


async def _async_main():
    """Run MCP server."""
    # Check database exists (only if not using PostgreSQL)
    if not db.is_postgres and not DB_PATH.exists():
        print(f"Database not found at {DB_PATH}", file=__import__('sys').stderr)
        print("Run: python scripts/download_taco.py && python scripts/build_db.py", file=__import__('sys').stderr)
        raise FileNotFoundError(f"Database not found: {DB_PATH}")
    
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options()
        )


def main():
    """Entry point for CLI."""
    import asyncio
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
