# MeteoPel - Previsão Meteorológica para Pelotas, RS

Este projeto contém os seguintes componentes:

1. **Script Python** (`get_meteo_data.py`) - Coleta dados meteorológicos da API Open-Meteo e gera um CSV
2. **Programa C** (`minha_previsao.c`) - Implementa um modelo Random Forest com OpenMP para prever chuva
3. **Programa CUDA** (`minha_previsao.cu`) - Mesma inferência executada na GPU
4. **Script Python** (`escalar_dados.py`) - Replica as amostras do CSV para testes de escalabilidade
5. **Notebook** (`colab_cuda.ipynb`) - Executa tudo no Google Colab, incluindo a comparação de desempenho

---

## 1. Script Python: `get_meteo_data.py`

### Descrição
Obtém dados meteorológicos históricos (últimos 14 dias) e previsão (próximo 1 dia) para Pelotas, RS (lat: -31.765, lon: -52.337) via API Open-Meteo. Calcula a variação de pressão em 3 horas (`delta_pressao`) e salva em `dados_pelotas.csv` no formato esperado pelo programa C.

### Dependências Python
| Biblioteca | Instalação |
|------------|------------|
| `pandas` | `pip install pandas` |
| `requests` | `pip install requests` |

**Instalação rápida:**
```bash
pip install pandas requests
```

Ou usando `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Execução
```bash
python get_meteo_data.py
```

**Saída esperada:**
```
Arquivo 'dados_pelotas.csv' gerado com sucesso contendo N linhas!
```

O arquivo `dados_pelotas.csv` terá as colunas:
- `temperature_2m` - Temperatura a 2m (°C)
- `relative_humidity_2m` - Umidade relativa a 2m (%)
- `surface_pressure` - Pressão superficial (hPa)
- `delta_pressao` - Variação de pressão em 3h (hPa)
- `wind_speed_10m` - Velocidade do vento a 10m (km/h)

---

## 2. Programa C: `minha_previsao.c`

### Descrição
Implementa um Random Forest sintético (100 árvores, 15 nós cada) para prever precipitação horária. Usa OpenMP para paralelizar a inferência entre amostras. Classifica o risco de chuva em 5 categorias.

### Dependências
| Biblioteca | Descrição |
|------------|-----------|
| `libm` (math.h) | Funções matemáticas (FLT_MAX, etc.) - linkada automaticamente com `-lm` |
| `OpenMP` (omp.h) | Paralelismo - requer suporte do compilador (`-fopenmp`) |

### Compilação

**GCC (Linux/macOS):**
```bash
gcc -O3 -fopenmp -o minha_previsao minha_previsao.c -lm
```

**Clang:**
```bash
clang -O3 -fopenmp -o minha_previsao minha_previsao.c -lm
```

> **Nota:** Em macOS com Homebrew, instale `libomp` se necessário: `brew install libomp`

### Execução
```bash
# Usa o arquivo padrão dados_pelotas.csv
./minha_previsao

# Ou especifica outro CSV
./minha_previsao outro_arquivo.csv
```

**Saída esperada:**
```
=== RANDOM FOREST - INFERENCIA OPENMP ===

Arquivo: dados_pelotas.csv
Amostras carregadas: N

Faixas observadas:
Feature 0: XX.XX a XX.XX
Feature 1: XX.XX a XX.XX
Feature 2: XX.XX a XX.XX
Feature 3: XX.XX a XX.XX
Feature 4: XX.XX a XX.XX

Threads OpenMP: 8
Tempo de inferencia: 0.00XXXX segundos

--- PREVISÃO DE CHUVA PARA A PRÓXIMA HORA (PELOTAS) ---
Hora [0] -> Estimativa:  XX.XX mm/h | Status: Chuva Leve / Garoa
Hora [1] -> Estimativa:  XX.XX mm/h | Status: Tempo Seco / Estável
...
```

---

## 3. Programa CUDA: `minha_previsao.cu`

### Descrição
Reimplementa em CUDA a etapa de inferência do `minha_previsao.c`. A leitura do CSV, o cálculo das faixas, a construção da floresta (mesma seed, `srand(42)`) e a impressão dos resultados continuam na CPU. A inferência é feita pelo kernel `predict_random_forest_kernel`, em que **cada thread CUDA processa uma amostra** (equivale a uma iteração do `#pragma omp parallel for` da versão OpenMP):

```c
int i = threadIdx.x + blockIdx.x * blockDim.x;
if (i < num_samples) { /* percorre as 100 árvores para a amostra i */ }
```

- **Lançamento:** 256 threads por bloco e `(num_samples + 255) / 256` blocos.
- **Transferências:** amostras (`features`) e floresta (`RandomForest`) da CPU para a GPU; previsões (`predictions`) da GPU para a CPU.
- **Tempos:** medidos com `cudaEvent`, separando o tempo do kernel e o tempo total (cópias + kernel + cópia de volta).
- **Erros:** todas as chamadas CUDA passam pela macro `CUDA_CHECK`. Se não houver GPU disponível, por exemplo, o programa informa o erro e encerra, em vez de imprimir previsões inválidas.

As previsões são idênticas às da versão OpenMP.

### Dependências
| Requisito | Descrição |
|-----------|-----------|
| GPU NVIDIA | Com suporte a CUDA |
| CUDA Toolkit | Compilador `nvcc` |

### Compilação
```bash
nvcc -O3 -arch=native -o meteo_cuda minha_previsao.cu
```

> `-arch=native` gera código para a GPU presente na máquina. Em versões antigas do CUDA, use a arquitetura da GPU (ex.: `-arch=sm_75` para a Tesla T4 do Colab).

### Execução
```bash
./meteo_cuda                  # usa dados_pelotas.csv
./meteo_cuda outro_arquivo.csv
```

**Saída esperada:**
```
=== RANDOM FOREST - INFERENCIA CUDA ===

Arquivo: dados_pelotas.csv
Amostras carregadas: N
...
Blocos: X | Threads por bloco: 256 | Threads totais: Y
Tempo do kernel: 0.000XXX segundos
Tempo total (H2D + kernel + D2H): 0.000XXX segundos

--- PREVISÃO DE CHUVA PARA A PRÓXIMA HORA (PELOTAS) ---
Hora [0] -> Estimativa:  XX.XX mm/h | Status: ...
```

---

## 4. Teste de escalabilidade: `escalar_dados.py`

O `dados_pelotas.csv` tem poucas centenas de amostras. Com tão pouco trabalho, os tempos das duas versões ficam abaixo de 1 ms e são dominados por custos fixos (criação de threads, lançamento do kernel, transferências), o que não permite avaliar bem o paralelismo.

O script replica as amostras N vezes, mantendo o cabeçalho. Como os valores são os mesmos, a floresta gerada e as previsões de cada amostra não mudam; muda apenas a quantidade de trabalho.

```bash
python escalar_dados.py dados_pelotas.csv 1000 dados_x1000.csv
./meteo_omp dados_x1000.csv
./meteo_cuda dados_x1000.csv
```

---

## 5. Execução no Google Colab: `colab_cuda.ipynb`

O notebook executa todo o fluxo em uma GPU do Colab: clona o repositório, gera os dados, compila as duas versões, executa e faz o teste de escalabilidade (fatores 1 a 10.000, mediana de 3 execuções), exibindo uma tabela com os tempos e o *speedup*.

1. Abra o notebook no Colab (**Arquivo → Abrir notebook → GitHub**).
2. Selecione **Ambiente de execução → Alterar o tipo de ambiente de execução → T4 GPU**.
3. Ajuste `REPO_URL` na célula de clonagem e execute todas as células.

---

## Fluxo Completo

```bash
# 1. Gerar dados meteorológicos
python get_meteo_data.py

# 2. Compilar o modelo C
gcc -O3 -fopenmp -o minha_previsao minha_previsao.c -lm

# 3. Executar a previsão
./minha_previsao

# 4. (Opcional) Versão CUDA
nvcc -O3 -arch=native -o meteo_cuda minha_previsao.cu
./meteo_cuda
```

---

## Estrutura do CSV de Entrada (esperado pelo C)

O programa C espera um CSV com **cabeçalho** e **5 colunas numéricas** na ordem:
1. temperature_2m
2. relative_humidity_2m
3. surface_pressure
4. delta_pressao
5. wind_speed_10m

Linhas com dados inválidos são ignoradas.

---

## Classificação de Risco de Chuva

| Precipitação (mm/h) | Classificação |
|---------------------|---------------|
| < 1.0 | Tempo Seco / Estável |
| 1.0 - 5.0 | Chuva Leve / Garoa |
| 5.0 - 15.0 | Chuva Moderada |
| 15.0 - 30.0 | ALERTA: Chuva Forte |
| ≥ 30.0 | PERIGO: Tempestade Severa |

---

## Requisitos do Sistema

- **Python 3.7+** com `pip`
- **Compilador C** com suporte a OpenMP (GCC 4.2+, Clang 3.7+)
- **Para a versão CUDA:** GPU NVIDIA e CUDA Toolkit (`nvcc`), ou o Google Colab com GPU
- Conexão com internet (para acessar a API Open-Meteo)

---

## Licença

Projeto educacional/experimental para fins de demonstração de Random Forest paralelo em C.