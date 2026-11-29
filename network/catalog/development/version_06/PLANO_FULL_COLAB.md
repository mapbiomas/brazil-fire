# version_06 · Plano full Colab

Objetivo: rodar o catálogo inteiro a partir do Colab, do M0 ao M9, com os parâmetros
vindos do arquivo da campanha. O GEE continua sendo o motor (as mesmas operações dos
scripts de hoje, pela API Python), mas ninguém precisa abrir o Code Editor para filtrar,
calcular estatística ou promover.

Base: version_05 (pacote `mapbiomas-fire-catalog`, célula 0 em formulário, tema e padrão
de UI). Plano de versões: notebook evolui até a version_09; a plataforma fica em
`network/catalog/platform/` e importa o pacote (ver `version_05/docs/backlog.md`).

## O que muda

| Etapa | Hoje (v05) | Na v06 |
| --- | --- | --- |
| M0 a M2 | Colab | Igual |
| M3 amostras | Code Editor (`M3_toolkit.js`) | **Fica no Code Editor** (decisão do Wallace). O notebook ganha só o inventário: amostras por região e período, balanço fogo / não-fogo |
| M4 e M5 | Colab | Igual; M4 grava a escolha de modelo por região |
| M6 | Colab | Igual |
| M7 ft00 | `M7_00_selection_merge.js` (1398 linhas) | `M7_merge.py`: junta regiões lendo a escolha de modelo gravada pelo M4 |
| M7 ft01 | `M7_01_probability_filter.js` | `M7_filters.py · probability()`: mantém `probability >= max(1, limiar_% × 10)`, grava `prob_threshold_pct` |
| M7 ft02 | `M7_02_lulc_filters.js` | `M7_filters.py · lulc()` e `isolated()`: classes LULC (global ou por região) e `minConnectedPixels` |
| M7 ft03 | `M7_03_temporal_filter.js` | `M7_filters.py · temporal()`: `monthsToLookBack` / `yearsToLookBack` |
| M8 | `M8_statistics.js` → CSV → Data Studio à mão | `M8_stats.py`: área queimada por região × período × classe LULC, por etapa, em tabela no próprio notebook e CSV no GCS |
| M9 | `M9_00_promote_ui.js` | `M9_promote.py`: grade etapa × proposta × data, promover / despromover com `ee.data.copyAsset` e metadados de origem |

## Regras

- **Parâmetros na campanha.** Novo bloco `filters` no JSON da campanha
  (`prob_threshold_pct`, `lulc_asset`, `lulc_last_year`, `lulc_classes_to_mask`,
  `lulc_by_region`, `min_connected_pixels`, `months_to_look_back`, `years_to_look_back`).
  O notebook mostra os valores num formulário e permite ajustar antes de exportar.
- **Mesmo resultado que o JS.** Cada filtro Python tem teste comparando com o script
  JS na mesma imagem de referência (contagem de pixels e área por região). Os scripts
  JS continuam no repositório até a paridade ser confirmada.
- **Agendar → executar.** M7 e M9 seguem a regra do M5: a coordenação agenda
  (etapa × período × proposta) e cada pessoa executa no seu Colab.
- **Antes e depois no mapa.** Visualização leve no notebook (tiles do EE num mapa
  ipyleaflet), com a mesma comparação ANTES / ELIMINADO / DEPOIS dos scripts.
- **Exportação pelo perfil pessoal.** Super Accounts está em sinal vermelho para o
  catálogo enquanto não exportar para o Google Cloud Storage.
- **Padrão de UI.** Cabeçalho comum, selo da campanha, cores do tema, textos pt/en/es.

## Ordem de trabalho (uma branch por passo)

1. `catalog/version-06-base`: copiar a version_05 para version_06, apontar notebooks e
   links para a nova pasta, versão do pacote `0.6.0.dev1`.
2. `catalog/v06-campanha-filtros`: bloco `filters` nos 16 arquivos de campanha, com os
   valores que estão hoje nos presets dos scripts JS.
3. `catalog/v06-m7-filtros`: `M7_filters.py` (ft01, ft02, ft03) + testes de paridade.
4. `catalog/v06-m7-merge`: `M7_merge.py` (ft00) lendo a escolha de modelo do M4.
5. `catalog/v06-m8-estatisticas`: `M8_stats.py` + tabela no notebook.
6. `catalog/v06-m9-promocao`: `M9_promote.py` + UI de promoção.
7. `catalog/v06-m3-inventario`: inventário de amostras no notebook.
8. `catalog/v06-notebooks`: células M7 a M9 nos 16 notebooks (via `build_notebooks.py`).

## Situação (2026-11-29)

Os 8 passos estão escritos, com testes que usam um `ee` falso (sem credenciais). As branches
ficaram empilhadas nesta ordem, uma por passo; algumas mudaram de nome no caminho:

| Ordem | Branch | O que tem |
|---|---|---|
| 1 | `catalog/version-06-plano` | este plano |
| 2 | `catalog/version-06-base` | cópia da v05, `0.6.0.dev1` |
| 3 | `catalog/v06-campanha-filtros` | bloco `filters` nas 16 campanhas |
| 4 | `catalog/v06-m7-filtros` | `M7_filters.py` (ft01-ft03) |
| 5 | `catalog/v06-m8-estatisticas` | `M8_stats.py` |
| 6 | `catalog/v06-m9-promocao` | `M9_promote.py` |
| 7 | `catalog/v06-m7-merge` | `M7_merge.py` (ft00), escolha por proposta no GCS |
| 8 | `catalog/v06-notebook-m7-m9` | `M7_ui`, `M8_ui`, `M9_ui` e as células nos 16 notebooks |
| 9 | `catalog/v06-m3-inventario` | `M3_inventory.py` e a célula de inventário |

**Falta, e só dá para fazer no Colab com Earth Engine:** a checagem de paridade pixel a pixel
de ft00 a ft03 contra os scripts JS (mesmo período, mesma região, comparar áreas do M8), e um
teste das três interfaces com uma campanha real. Até lá, a coluna "Colab" da tabela de
módulos continua marcada como em teste.

## Fora da v06

- Toolkit de amostras no notebook (desejo registrado; Code Editor continua).
- Índices calculados na hora (registro de features) e painel de comparação de modelos:
  podem entrar na v06 ou na v07, conforme a ordem acima andar.
- Plataforma web, autenticação e equipes: linha `platform/`.
