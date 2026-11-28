"""
Gera um CSV maior replicando as amostras de um CSV existente.

O arquivo dados_pelotas.csv tem poucas centenas de amostras, o que é
pouco para avaliar o desempenho da inferência paralela. Este script
repete as linhas de dados N vezes (mantendo o cabeçalho), produzindo
entradas maiores para os programas OpenMP e CUDA.

Como os valores são os mesmos, as faixas observadas, a floresta
gerada e as previsões de cada amostra também são as mesmas; muda
apenas a quantidade de trabalho.

Uso:
    python escalar_dados.py dados_pelotas.csv 100 dados_x100.csv
"""

import sys

if len(sys.argv) != 4:
    print("Uso: python escalar_dados.py <entrada.csv> <fator> <saida.csv>")
    sys.exit(1)

entrada, fator, saida = sys.argv[1], int(sys.argv[2]), sys.argv[3]

with open(entrada) as f:
    cabecalho = f.readline()
    linhas = [l if l.endswith("\n") else l + "\n" for l in f if l.strip()]

with open(saida, "w") as f:
    f.write(cabecalho)
    for _ in range(fator):
        f.writelines(linhas)

print(f"Arquivo '{saida}' gerado com {len(linhas) * fator} amostras "
      f"({len(linhas)} x {fator}).")
