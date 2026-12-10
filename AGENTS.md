# Diretrizes do Projeto: Calculadora Numérica de Vigas

## Objetivo
Desenvolver uma aplicação web em Python + Streamlit para análise de vigas submetidas a cargas distribuídas com apoios de 1º, 2º e 3º gênero, aplicando métodos numéricos implementados manualmente para fins acadêmicos (Cálculo Numérico).

## Arquitetura Obrigatória
Manter separação estrita entre núcleo numérico, física da viga e interface:
- `src/metodos_numericos.py`: implementações puras dos métodos numéricos (sem dependências de Streamlit ou visualização).
- `src/viga_solver.py`: modelagem estrutural da viga (apoios de 1º, 2º e 3º gênero, carregamento $q(x)$, reações, cortante $V(x)$, momento fletor $M(x)$ e linha elástica $y(x)$).
- `app.py`: interface web em Streamlit + gráficos interativos em Plotly.
- `tests/`: testes automatizados em `pytest` comparando soluções numéricas com soluções analíticas clássicas.

## Regras para Métodos Numéricos (CRÍTICO)
1. **Proibido usar solvers prontos de caixa-preta** em `src/metodos_numericos.py` (NÃO usar `np.linalg.solve`, `scipy.linalg`, `scipy.integrate`, `scipy.optimize` ou equivalentes).
2. Todos os métodos devem ser implementados passo a passo usando apenas estruturas básicas do Python e arrays do `numpy`:
   - **Sistemas Lineares:** Eliminação de Gauss com pivoteamento parcial.
   - **Integração Numérica:** Regra dos Trapézios Composta e Regra 1/3 de Simpson Composta.
   - **Busca de Raízes:** Método da Bisseção (para localizar $V(x) = 0$ e encontrar $M_{\max}$).
   - **EDOs / Linha Elástica:** Método das Diferenças Finitas Centradas ($EI\,y''(x) = M(x)$), montando a matriz e resolvendo com a Eliminação de Gauss implementada no projeto.

## Convenções de Engenharia e Unidades
- Sistema Internacional: comprimento $L$ em $\text{m}$, carga distribuída $q(x)$ em $\text{kN/m}$ (positiva para baixo), rigidez $EI$ em $\text{kN}\cdot\text{m}^2$.
- Esforços internos: $V(x)$ em $\text{kN}$ e $M(x)$ em $\text{kN}\cdot\text{m}$ seguindo a convenção padrão da Resistência dos Materiais (momento positivo traciona as fibras inferiores).
- Documentar claramente no código as condições de contorno dos apoios:
  - **1º gênero (móvel):** restringe deslocamento vertical ($y = 0$, $R_y \neq 0$).
  - **2º gênero (fixo):** restringe deslocamentos vertical e horizontal ($y = 0$, $R_y \neq 0$, $R_x = 0$ sem cargas axiais).
  - **3º gênero (engaste):** restringe deslocamentos e rotação ($y = 0$, $y' = 0$, $R_y \neq 0$, $M_{\text{reação}} \neq 0$).

## Padrão de Código e Testes
- Escrever docstrings, comentários e textos de interface em português (pt-BR).
- Usar type hints em todas as funções de `src/`.
- Toda nova função matemática deve ter pelo menos um teste unitário em `tests/` validando contra solução analítica conhecida (tolerância documentada).
- Sempre rodar `pytest` após alterações em `src/`.