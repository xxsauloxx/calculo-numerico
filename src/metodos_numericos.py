"""Implementações manuais de métodos numéricos para a Calculadora de Vigas.

Este módulo contém implementações puras usando apenas estruturas básicas
do Python e arrays do NumPy, sem utilizar solvers prontos de caixa-preta
(como ``np.linalg.solve``, ``scipy.linalg``, ``scipy.integrate`` ou
``scipy.optimize``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import numpy as np


def eliminacao_gauss(
    A: Sequence[Sequence[float]] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    """Resolve o sistema linear A * x = b via Eliminação de Gauss com pivoteamento parcial.

    Parâmetros
    ----------
    A : Sequence[Sequence[float]] | np.ndarray
        Matriz de coeficientes quadrada de dimensão ``(n, n)``.
    b : Sequence[float] | np.ndarray
        Vetor dos termos independentes de comprimento ``n``.
    tol : float, opcional
        Tolerância mínima para o módulo do pivô. Valores menores ou iguais
        a ``tol`` indicam matriz singular ou mal condicionada (padrão: ``1e-12``).

    Retorna
    -------
    np.ndarray
        Vetor solução ``x`` de dimensão ``(n,)`` com tipo ``float``.

    Lança
    -----
    ValueError
        Se ``A`` não for matriz quadrada não vazia, se ``b`` não tiver dimensão
        compatível, se ``tol <= 0`` ou se a matriz for singular/mal condicionada.
    """
    if tol <= 0.0:
        raise ValueError("A tolerância 'tol' deve ser estritamente positiva.")

    matriz = np.array(A, dtype=float, copy=True)
    vetor_b = np.array(b, dtype=float, copy=True)

    if matriz.ndim != 2 or matriz.shape[0] == 0 or matriz.shape[0] != matriz.shape[1]:
        raise ValueError("A matriz 'A' deve ser bidimensional, quadrada e não vazia.")

    n = matriz.shape[0]
    if vetor_b.ndim != 1 or vetor_b.shape[0] != n:
        raise ValueError(
            f"O vetor 'b' deve ser unidimensional com {n} elementos."
        )

    # Fase 1: Eliminação progressiva com pivoteamento parcial
    for k in range(n):
        # Seleciona a linha p >= k com maior |matriz[p, k]| para estabilidade numérica
        indice_pivo = k
        maior_valor = abs(matriz[k, k])
        for i in range(k + 1, n):
            valor_atual = abs(matriz[i, k])
            if valor_atual > maior_valor:
                maior_valor = valor_atual
                indice_pivo = i

        if maior_valor <= tol:
            raise ValueError(
                "Matriz singular ou mal condicionada: pivô nulo ou abaixo da tolerância."
            )

        if indice_pivo != k:
            matriz[[k, indice_pivo]] = matriz[[indice_pivo, k]]
            vetor_b[[k, indice_pivo]] = vetor_b[[indice_pivo, k]]

        pivo = matriz[k, k]
        for i in range(k + 1, n):
            fator = matriz[i, k] / pivo
            if fator != 0.0:
                matriz[i, k:] = matriz[i, k:] - fator * matriz[k, k:]
                matriz[i, k] = 0.0
                vetor_b[i] = vetor_b[i] - fator * vetor_b[k]

    # Fase 2: Substituição regressiva
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        soma = 0.0
        for j in range(i + 1, n):
            soma += matriz[i, j] * x[j]
        x[i] = (vetor_b[i] - soma) / matriz[i, i]

    return x


def _validar_malha_discreta(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Valida e converte os vetores de abscissas ``x`` e ordenadas ``y``."""
    arr_x = np.array(x, dtype=float, copy=True)
    arr_y = np.array(y, dtype=float, copy=True)

    if arr_x.ndim != 1 or arr_y.ndim != 1:
        raise ValueError("Os vetores 'x' e 'y' devem ser unidimensionais.")
    if arr_x.shape[0] != arr_y.shape[0]:
        raise ValueError("Os vetores 'x' e 'y' devem possuir o mesmo comprimento.")
    if arr_x.shape[0] < 2:
        raise ValueError("São necessários pelo menos 2 pontos para integração.")
    if not np.all(np.diff(arr_x) > 0.0):
        raise ValueError("O vetor 'x' deve ser estritamente crescente.")

    return arr_x, arr_y


def regra_trapezios(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    acumulado: bool = False,
) -> float | np.ndarray:
    """Calcula a integral numérica pela Regra dos Trapézios Composta.

    Suporta malhas uniformes e não uniformes. No modo acumulado, retorna o
    vetor da integral definida desde ``x[0]`` até cada ponto ``x[i]``.

    Parâmetros
    ----------
    x : Sequence[float] | np.ndarray
        Vetor estritamente crescente das posições na abscissa.
    y : Sequence[float] | np.ndarray
        Vetor dos valores da função correspondentes a ``x``.
    acumulado : bool, opcional
        Se ``True``, retorna um ``np.ndarray`` com a integral acumulada em cada
        ponto (com ``resultado[0] = 0.0``). Se ``False``, retorna o escalar
        da integral total (padrão: ``False``).

    Retorna
    -------
    float | np.ndarray
        Valor escalar da integral definida ou vetor da integral acumulada.
    """
    arr_x, arr_y = _validar_malha_discreta(x, y)
    n = arr_x.shape[0]

    areas_parciais = np.zeros(n - 1, dtype=float)
    for i in range(n - 1):
        h_i = arr_x[i + 1] - arr_x[i]
        areas_parciais[i] = 0.5 * (arr_y[i] + arr_y[i + 1]) * h_i

    if not acumulado:
        return float(np.sum(areas_parciais))

    integral_acumulada = np.zeros(n, dtype=float)
    for i in range(n - 1):
        integral_acumulada[i + 1] = integral_acumulada[i] + areas_parciais[i]
    return integral_acumulada


def regra_simpson(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    acumulado: bool = False,
) -> float | np.ndarray:
    """Calcula a integral numérica pela Regra de Simpson Composta em malha uniforme.

    Para um número par de subintervalos, aplica diretamente a Regra 1/3 de
    Simpson Composta. Para um número ímpar de subintervalos (``m >= 3``),
    combina a Regra 1/3 nos primeiros ``m - 3`` subintervalos com a Regra 3/8
    de Simpson nos últimos 3 subintervalos, mantendo ordem de precisão ``O(h^4)``
    e exatidão até polinômios de grau 3. Caso haja apenas 1 subintervalo (2 pontos),
    utiliza a Regra do Trapézio como caso limite.

    Parâmetros
    ----------
    x : Sequence[float] | np.ndarray
        Vetor estritamente crescente e uniformemente espaçado das abscissas.
    y : Sequence[float] | np.ndarray
        Vetor dos valores da função correspondentes a ``x``.
    acumulado : bool, opcional
        Se ``True``, retorna a integral acumulada desde ``x[0]`` até cada ``x[i]``
        (com ``resultado[0] = 0.0`` e ``resultado[-1]`` idêntico ao modo discreto).
        Se ``False``, retorna o escalar da integral total (padrão: ``False``).

    Retorna
    -------
    float | np.ndarray
        Valor escalar da integral definida ou vetor da integral acumulada.

    Lança
    -----
    ValueError
        Se a malha não for válida ou não for uniformemente espaçada.
    """
    arr_x, arr_y = _validar_malha_discreta(x, y)
    n = arr_x.shape[0]
    m = n - 1  # Número de subintervalos

    diferencas = np.diff(arr_x)
    h = float(diferencas[0])
    if not np.allclose(diferencas, h, rtol=1e-6, atol=1e-9):
        raise ValueError(
            "A Regra de Simpson requer que o vetor 'x' seja uniformemente espaçado."
        )

    if m == 1:
        area = 0.5 * h * float(arr_y[0] + arr_y[1])
        if acumulado:
            return np.array([0.0, area], dtype=float)
        return area

    if not acumulado:
        if m % 2 == 0:
            return _simpson_um_terco_uniforme(arr_y, h, 0, m)
        # Número ímpar de subintervalos (m >= 3): 1/3 até m - 3 e 3/8 nos 3 finais
        indice_corte = m - 3
        soma_um_terco = (
            _simpson_um_terco_uniforme(arr_y, h, 0, indice_corte)
            if indice_corte > 0
            else 0.0
        )
        soma_tres_oitavos = _simpson_tres_oitavos_bloco(arr_y, h, indice_corte)
        return soma_um_terco + soma_tres_oitavos

    # Modo acumulado: preserva ordem cúbica e garante acc[-1] == modo discreto
    acc = np.zeros(n, dtype=float)
    # Primeiro subintervalo [x_0, x_1] usando interpolação quadrática em 3 pontos
    acc[1] = (h / 12.0) * (5.0 * arr_y[0] + 8.0 * arr_y[1] - arr_y[2])

    for i in range(2, n):
        if i % 2 == 0:
            # Acumula dois subintervalos [x_{i-2}, x_i] pela regra 1/3 de Simpson
            acc[i] = acc[i - 2] + (h / 3.0) * (
                arr_y[i - 2] + 4.0 * arr_y[i - 1] + arr_y[i]
            )
        else:
            # Para índice ímpar >= 3, fecha os últimos 3 subintervalos com a regra 3/8
            acc[i] = acc[i - 3] + _simpson_tres_oitavos_bloco(arr_y, h, i - 3)

    return acc


def _simpson_um_terco_uniforme(
    y: np.ndarray,
    h: float,
    inicio: int,
    fim: int,
) -> float:
    """Aplica a Regra 1/3 de Simpson Composta no trecho par ``[inicio, fim]``."""
    soma_impares = 0.0
    for i in range(inicio + 1, fim, 2):
        soma_impares += float(y[i])

    soma_pares = 0.0
    for i in range(inicio + 2, fim, 2):
        soma_pares += float(y[i])

    return (h / 3.0) * (
        float(y[inicio]) + float(y[fim]) + 4.0 * soma_impares + 2.0 * soma_pares
    )


def _simpson_tres_oitavos_bloco(y: np.ndarray, h: float, inicio: int) -> float:
    """Aplica a Regra 3/8 de Simpson nos 3 subintervalos a partir de ``inicio``."""
    return (3.0 * h / 8.0) * float(
        y[inicio] + 3.0 * y[inicio + 1] + 3.0 * y[inicio + 2] + y[inicio + 3]
    )


def bissecao(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> tuple[float, int]:
    """Encontra uma raiz de ``f(x) = 0`` no intervalo ``[a, b]`` pelo Método da Bisseção.

    Parâmetros
    ----------
    f : Callable[[float], float]
        Função contínua real de uma variável.
    a : float
        Extremidade inferior do intervalo inicial.
    b : float
        Extremidade superior do intervalo inicial (deve satisfazer ``a < b``).
    tol : float, opcional
        Tolerância de parada para ``|f(m)|`` e metade do comprimento do intervalo
        (padrão: ``1e-6``).
    max_iter : int, opcional
        Número máximo de iterações permitidas (padrão: ``100``).

    Retorna
    -------
    tuple[float, int]
        Tupla ``(raiz, num_iteracoes)`` com a aproximação da raiz e a quantidade
        de iterações realizadas.

    Lança
    -----
    ValueError
        Se ``a >= b``, ``tol <= 0``, ``max_iter < 1`` ou se ``f(a)`` e ``f(b)``
        não possuírem sinais opostos (sem garantia de mudança de sinal).
    """
    if a >= b:
        raise ValueError("O intervalo inicial deve satisfazer 'a < b'.")
    if tol <= 0.0:
        raise ValueError("A tolerância 'tol' deve ser estritamente positiva.")
    if max_iter < 1:
        raise ValueError("O número máximo de iterações deve ser >= 1.")

    esq = float(a)
    dir_ = float(b)
    fa = float(f(esq))
    fb = float(f(dir_))

    if fa == 0.0:
        return esq, 0
    if fb == 0.0:
        return dir_, 0
    if fa * fb > 0.0:
        raise ValueError(
            "A função não muda de sinal nas extremidades do intervalo [a, b]."
        )

    for iteracao in range(1, max_iter + 1):
        meio = 0.5 * (esq + dir_)
        fm = float(f(meio))

        if abs(fm) <= tol or 0.5 * (dir_ - esq) <= tol:
            return meio, iteracao

        if fa * fm < 0.0:
            dir_ = meio
            fb = fm
        else:
            esq = meio
            fa = fm

    return 0.5 * (esq + dir_), max_iter
