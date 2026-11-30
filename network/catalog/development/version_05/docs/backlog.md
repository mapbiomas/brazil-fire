# Backlog — MapBiomas Fire Monitor

Ideias registradas para depois; nenhuma delas está implementada.

## 1. Sensor VIIRS

- **Status:** não implementado (nenhuma referência no pipeline).
- **Produto a definir:** `VNP09GA` (diário, 500 m / 1 km), `VNP09H1` (8 dias, 500 m)
  ou outro produto VIIRS compatível com as 6 bandas espectrais + NBR.
- **Onde implementar:**
  - `M1_export_logic.py`: novo branch de coleção e `process_viirs` (máscara de QA,
    seleção/renomeação de bandas, `nbr` e `dayOfYear`).
  - `M0_auth_config.py`: `get_sensor_scale`, `get_sensor_start_year` (NPP: 2012)
    e `known_sensors` em `get_model_scale`.
  - `M_mosaics.py`: incluir `viirs` nos métodos suportados (opcional).
  - `M_blocklist.py`: preencher `BLOCKLIST_SOURCES['viirs']` quando existir lista.
- **Decisões pendentes:** produto, bandas, QA, escala e semântica da blocklist
  (granulo/tile vs. índice temporal).

## 2. Backend de inferência para modelos maiores

- **Atual:** forward pass NumPy (`M_dnn.py`), thread-safe e adequado à DNN
  pequena (4→N→1) usada hoje; sem TensorFlow no M5.
- **Quando entrar CNN/GPU:** avaliar ONNX Runtime, TF Lite ou um processo
  dedicado de inferência, mantendo o contrato `weights.npz` + `metadata.json`
  ou criando um exportador explícito.

## 3. Períodos temporais adicionais

- **Base pronta:** `M_periods.py` centraliza o registry; anual e mensal já
  passam por `parse_period`/`list_periods`. Semestral e trimestral estão
  declarados no registry, mas desabilitados.
- **Desejos:** semestral (6 meses), trimestral (3 meses), bimestral (2 meses) e
  bianual (2 anos).
- **Situação atual:** `monthly` e `yearly` estão fixos em:
  - `M0_auth_config.py` (validação, paths GCS/GEE, `mosaic_name`);
  - `M1_export_ui.py` (grade de anos/meses e datas de export);
  - `M2_mosaic_logic.py` / `M2_mosaic_ui.py` (montagem e grid);
  - `M_cache.py` (varredura de assets/chunks);
  - `M4_data_extractor.py`, `M5_inference.py`, `M6_publisher.py` (paths e metadados).
- **Proposta:** registry `PERIODS` em M0 com duração, rótulo, pasta e função
  `period_key(year, month, period)` / `period_dates(...)`; migrar os branches
  `if period == 'monthly'` para essas funções.
- **Decisões pendentes:** nomenclatura (`2026_S1`, `2026_Q1`, `2026_B1`,
  `2024_2025`), pastas (`SEMIANNUAL`, `QUARTERLY`, `BIMONTHLY`, `BIENNIAL`) e
  compatibilidade com os dados monthly/yearly existentes.

## Revisão do version_04 (2026-11-29)

Críticas levantadas no mapa do ecossistema. Registradas para depois; o
version_05 começou só pelo pacote, pela célula 0 e pelo tema das interfaces.

### Replicar em qualquer região

- **Sub-áreas e países fora da América do Sul.** Os prefixos assumem
  `sudamerica/<país>/CATALOG_01` e `projects/mapbiomas-<país>`. Uma região
  arbitrária (um bioma, um estado, um país tropical sem projeto MapBiomas) não
  tem caminho natural. Proposta a discutir: a campanha declarar `region`/`scope`
  e os roots seguirem um padrão neutro.
- **Dependência de acesso privado.** Bucket `mapbiomas-fire`, conta de serviço
  e toolkit GEE no repositório `mapbiomasworkspace1` impedem quem está fora da
  rede de rodar de ponta a ponta. Documentar um modo "bucket próprio + projeto
  próprio" e marcar o que exige acesso.
- **Períodos e sensores fixos em vários módulos** (ver itens 1 e 3 acima).

### Interface e notebooks

- Cada módulo tem a sua UI grande e própria (M1 793, M2 887, M4 1119, M5 1408
  linhas). O tema terroso entrou pelo `PipelineStepUI`, mas as cores inline de
  cada módulo (M5: ~50, M4: ~17) ainda são as do version_04.
- Os 16 notebooks agora são gerados (`tools/build_notebooks.py`), mas as células
  dos módulos continuam específicas da campanha (anos em `run_ui(years=...)`,
  `periodicity_active` no M5, links do M7 por país). Se a pessoa trocar a
  campanha no formulário da célula 0, essas células não acompanham. Caminho
  natural: as UIs lerem anos e periodicidade da campanha ativa e um notebook
  único por tipo (monitor/coleção).
- Experimento U-Net da Vera (branch `classification-unet`, sem PR) tem
  interface em abas (config, treino, classificação); alinhar antes de redesenhar
  as UIs.

### Repositório

- `AGENTS.md` ainda diz que `version_03` e `production` são espelhos; desde
  2026-11-16 o par é `version_04` ↔ `production`.
- `tests/test_m2_assembly.py::test_chunks_flow_through_mask_and_cog_before_upload_and_cleanup`
  falha também no version_04 (pixel mascarado sai `10` em vez de `0`); investigar
  se é versão do rasterio/GDAL ou regressão.

## Pedidos do Wallace (2026-11-29, tarde)

- **M3 no notebook (desejo, sem pressa).** Toolkit de amostras dentro do
  notebook, com atenção às blocklists e às alternativas do toolkit do GEE (é
  melhorar, não só simplificar). Por enquanto seguimos com o Code Editor, que
  funciona; o notebook pode mostrar só o inventário de amostras.
- **M1/M2:** só design, aplicando o padrão de UI. Feito em 2026-11-29: cabeçalho comum (`module_header_html`), selo da campanha ativa no lugar de "MapBiomas Fire Monitor" fixo e cores só do tema.
- **M4:** painel de treino ao vivo (rede com neurônios acendendo por
  checkpoint, curvas, histograma, viagem no tempo) — primeira versão em
  `core/M4_netviz.py`. Falta o painel de comparação de modelos.
- **Índices na hora (M4 + M5):** registro único de features (mesmas fórmulas
  do `unet_features.py` da Vera), calculado em NumPy sobre o bloco já lido;
  `features_input` no metadata do modelo; VRT opcional para ver no QGIS.
- **M5:** manter agendar → executar (coordenação agenda, colaboradores executam).
- **M6/M7:** rever fluxos; escolha do modelo por região no M4 com métricas,
  parâmetros dos filtros vindos da campanha, M8 automático.
- Fluxograma atual e ideal: https://claude.ai/artifact/SWN59cCgnGWEHNoReysdFo

## Plano de versões (Wallace, 2026-11-29)

- **version_05:** pacote no PyPI e interface (formulário da célula 0, tema, painel do treino, padrão de UI no M1 e no M2).
- **version_06:** plano "full Colab": o que hoje sai para o Code Editor ou para fora do fluxo passa a rodar no Colab, onde for possível.
- **version_07 a 09:** últimas mudanças no notebook; depois da 09, só correções.
- **Plataforma:** pasta `network/catalog/platform/` ao lado de `development`, sempre com a versão mais atual (versões em tags `platform-vX.Y.Z`). Pessoa autenticada gerencia as campanhas dela e das equipes, aceita outros classificadores e formatos de predição e opera com os privilégios de hoje, via Google Groups. Importa o pacote `mapbiomas-fire-catalog` em vez de copiar os módulos.
- **Super Accounts:** sinal vermelho para o catálogo enquanto a mbsa não exportar para o Google Cloud Storage. A plataforma copia o padrão dela (cliente, CLI e web sobre a mesma API), não a fila.
