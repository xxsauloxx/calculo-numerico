# Calculadora Numérica de Vigas (VIGA CAD)

Aplicação web acadêmica em Python e Streamlit para análise estrutural de vigas planas. O projeto foi desenvolvido para a disciplina de Cálculo Numérico com foco em transparência algorítmica: toda a álgebra linear, integração numérica, busca de raízes e discretização estrutural foi escrita manualmente em Python e NumPy, sem solvers de caixa-preta como `scipy` ou `np.linalg.solve`.

## Recursos da interface

A interface opera em tela cheia com um editor CAD bidirecional em HTML5 e SVG inspirado no Ftool:

- Modelagem livre sobre malha quadriculada com snap configurável (`0.25 m`, `0.50 m` ou `1.00 m`), zoom no cursor e pan.
- Inserção e edição por clique, arraste ou seleção direta com janela modal de confirmação.
- Apoios de 1º gênero (móvel), 2º gênero (fixo) e 3º gênero (engaste) em qualquer posição da barra.
- Rótulas internas para montagem de vigas Gerber, desacoplando a rotação entre trechos e garantindo momento fletor nulo na articulação.
- Carregamentos combinados: forças pontuais em kN, momentos concentrados em kN·m e cargas distribuídas uniformes, triangulares ou trapezoidais por trecho.
- Quatro modos de visualização sobre a própria viga: modelo estrutural com reações, diagrama de esforço cortante $V(x)$, diagrama de momento fletor $M(x)$ e linha elástica deformada $y(x)$.
- Exemplos prontos (biapoiada, em balanço, viga Gerber e viga com balanço duplo), alternância entre tema escuro e claro e gavetas flutuantes para resultados e análise de convergência.

## Métodos numéricos implementados

Os algoritmos matemáticos ficam isolados em `src/metodos_numericos.py` e alimentam o motor estrutural em `src/viga_solver.py`:

1. **Eliminação de Gauss com pivoteamento parcial (`eliminacao_gauss`):** resolve os sistemas lineares $K u = F$ da formulação estrutural e identifica matrizes singulares quando a estrutura configurada é hipostática ou forma um mecanismo instável.
2. **Elementos Finitos 1D de Euler-Bernoulli (`resolver_viga_geral`):** monta a matriz de rigidez global com funções de forma cúbicas de Hermite e nós posicionados exatamente nos apoios, rótulas e pontos de carga, desacoplando os graus de liberdade de rotação nas rótulas Gerber. Para casos clássicos de referência e para o estudo de convergência, `resolver_viga` também resolve a equação da linha elástica $EI\,y''(x) = M(x)$ por Diferenças Finitas Centradas.
3. **Integração numérica (`regra_trapezios` e `regra_simpson`):** calcula forças nodais equivalentes e integra os diagramas de esforço cortante e momento fletor nos modos discreto e acumulado. Quando a malha tem número ímpar de subintervalos, `regra_simpson` combina a Regra 1/3 de Simpson com a Regra 3/8 nos três subintervalos finais.
4. **Método da Bisseção (`bissecao`):** localiza os pontos onde $V(x) = 0$ nos trechos da viga para determinar com precisão a posição e o valor do momento fletor máximo.

## Convenções de engenharia e unidades

Todos os cálculos seguem o Sistema Internacional (SI):

- Comprimento $L$ em $\text{m}$ e rigidez à flexão $EI$ em $\text{kN}\cdot\text{m}^2$.
- Cargas distribuídas $q(x)$ em $\text{kN/m}$ e forças pontuais em $\text{kN}$, adotadas positivas para baixo.
- Momentos concentrados e momentos fletores $M(x)$ em $\text{kN}\cdot\text{m}$ (momento positivo traciona as fibras inferiores).
- Esforço cortante $V(x)$ em $\text{kN}$ e deslocamento vertical $y(x)$ em $\text{m}$ (exibido em $\text{mm}$ na interface).
- Condições de contorno: o apoio de 1º gênero restringe $y = 0$ ($R_y \neq 0$); o de 2º gênero restringe os deslocamentos vertical e horizontal ($y = 0$, $R_y \neq 0$, $R_x = 0$ sem cargas axiais); e o de 3º gênero restringe deslocamentos e rotação ($y = 0$, $y' = 0$, $R_y \neq 0$, $M_{\text{reação}} \neq 0$).

## Estrutura do projeto

```text
calculo-numerico/
├── .streamlit/
│   └── config.toml                 # Tema padrão do Streamlit
├── components/
│   └── cad_canvas/
│       └── index.html              # Editor CAD interativo (SVG + JS puro)
├── src/
│   ├── __init__.py
│   ├── metodos_numericos.py        # Gauss, Trapézios, Simpson e Bisseção
│   └── viga_solver.py              # Solver MEF 1D, MDF e cargas distribuídas
├── tests/
│   ├── test_metodos_numericos.py   # Validação unitária dos métodos numéricos
│   └── test_viga_solver.py         # Validação contra fórmulas analíticas
├── app.py                          # Aplicação Streamlit em tela cheia
├── requirements.txt                # Dependências Python para execução e testes
└── AGENTS.md                       # Diretrizes técnicas e regras do projeto
```

## Como executar localmente

Crie e ative um ambiente virtual Python (opcional, mas recomendado), instale as dependências e inicie o servidor do Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para rodar a suíte de testes automatizados que compara os resultados numéricos com as soluções analíticas da Resistência dos Materiais:

```bash
python -m pytest -v
```
