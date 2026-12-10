"""Testes unitários para o núcleo de métodos numéricos (``src/metodos_numericos.py``).

Todos os testes comparam os resultados numéricos com soluções analíticas
exatas ou conhecidas, com tolerâncias documentadas.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.metodos_numericos import (
    bissecao,
    eliminacao_gauss,
    regra_simpson,
    regra_trapezios,
)


# ---------------------------------------------------------------------------
# Testes de Eliminação de Gauss com Pivoteamento Parcial
# ---------------------------------------------------------------------------


def test_eliminacao_gauss_sistema_3x3_exato() -> None:
    """Resolve sistema linear 3x3 conhecido. Tolerância: atol=1e-10."""
    A = [
        [2.0, 1.0, -1.0],
        [-3.0, -1.0, 2.0],
        [-2.0, 1.0, 2.0],
    ]
    b = [8.0, -11.0, -3.0]
    solucao_exata = np.array([2.0, 3.0, -1.0])

    x = eliminacao_gauss(A, b)

    assert np.allclose(x, solucao_exata, atol=1e-10)


def test_eliminacao_gauss_com_pivoteamento_parcial() -> None:
    """Exige troca de linhas (pivô inicial zero na diagonal). Tolerância: atol=1e-10."""
    A = np.array(
        [
            [0.0, 2.0, 1.0],
            [1.0, -2.0, -3.0],
            [-1.0, 1.0, 2.0],
        ],
        dtype=float,
    )
    b = np.array([5.0, -6.0, 3.0], dtype=float)
    # Verificação analítica: 2(2)+1(1)=5; 1-2(2)-3(1)=-6; -1+2+2(1)=3 -> x = [1, 2, 1]
    solucao_exata = np.array([1.0, 2.0, 1.0])

    A_copia = A.copy()
    b_copia = b.copy()
    x = eliminacao_gauss(A, b)

    assert np.allclose(x, solucao_exata, atol=1e-10)
    # Garante que os arrays originais não foram modificados in-place
    assert np.array_equal(A, A_copia)
    assert np.array_equal(b, b_copia)


def test_eliminacao_gauss_matriz_singular_e_dimensoes_invalidas() -> None:
    """Deve lançar ValueError para matriz singular ou dimensões incompatíveis."""
    A_singular = [
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [1.0, 1.0, 1.0],
    ]
    with pytest.raises(ValueError, match="singular"):
        eliminacao_gauss(A_singular, [1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        eliminacao_gauss([[1.0, 2.0]], [1.0])

    with pytest.raises(ValueError):
        eliminacao_gauss([[1.0, 0.0], [0.0, 1.0]], [1.0])


# ---------------------------------------------------------------------------
# Testes da Regra dos Trapézios Composta
# ---------------------------------------------------------------------------


def test_regra_trapezios_linear_exato() -> None:
    """Para função linear f(x) = 3x + 2 em [0, 4], integral exata é 32.0 (atol=1e-12)."""
    x = np.linspace(0.0, 4.0, 5)
    y = 3.0 * x + 2.0
    integral_exata = 32.0

    resultado = regra_trapezios(x, y)

    assert isinstance(resultado, float)
    assert math.isclose(resultado, integral_exata, abs_tol=1e-12)


def test_regra_trapezios_acumulado_e_malha_nao_uniforme() -> None:
    """Valida modo acumulado em malha não uniforme para f(x) = 2x (primitiva x^2)."""
    x = np.array([0.0, 0.5, 1.5, 3.0, 4.0])
    y = 2.0 * x
    primitiva_exata = x**2  # integral de 0 a x de 2t dt = x^2

    acc = regra_trapezios(x, y, acumulado=True)

    assert isinstance(acc, np.ndarray)
    assert acc.shape == x.shape
    # Para função linear, a regra dos trapézios é exata em cada ponto (atol=1e-12)
    assert np.allclose(acc, primitiva_exata, atol=1e-12)


def test_regra_trapezios_quadratica_convergencia() -> None:
    """Para f(x) = x^2 em [0, 3] (exato 9.0), erro com h=0.01 é O(h^2) < 1e-3."""
    x = np.linspace(0.0, 3.0, 301)
    y = x**2

    resultado = regra_trapezios(x, y)

    assert math.isclose(resultado, 9.0, abs_tol=1e-3)


def test_regra_trapezios_entradas_invalidas() -> None:
    """Valida erros para vetores com poucos pontos, tamanhos distintos ou x decrescente."""
    with pytest.raises(ValueError):
        regra_trapezios([0.0], [1.0])
    with pytest.raises(ValueError):
        regra_trapezios([0.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        regra_trapezios([0.0, 2.0, 1.0], [0.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# Testes da Regra de Simpson Composta (1/3 + 3/8 para m ímpar)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_subintervalos", [2, 4, 6, 10])
def test_regra_simpson_polinomio_cubico_par_exato(num_subintervalos: int) -> None:
    """Simpson deve ser exato para polinômio cúbico com m par. Tolerância: atol=1e-12."""
    # f(x) = 2x^3 - 3x^2 + 4x - 1; F(x) = 0.5x^4 - x^3 + 2x^2 - x
    # Em [0, 2]: F(2) - F(0) = 8 - 8 + 8 - 2 = 6.0
    x = np.linspace(0.0, 2.0, num_subintervalos + 1)
    y = 2.0 * x**3 - 3.0 * x**2 + 4.0 * x - 1.0

    resultado = regra_simpson(x, y)

    assert isinstance(resultado, float)
    assert math.isclose(resultado, 6.0, abs_tol=1e-12)


@pytest.mark.parametrize("num_subintervalos", [3, 5, 7, 11])
def test_regra_simpson_polinomio_cubico_impar_exato(num_subintervalos: int) -> None:
    """Com m ímpar >= 3 (1/3 + 3/8), Simpson mantém exatidão para grau <= 3 (atol=1e-12)."""
    x = np.linspace(0.0, 2.0, num_subintervalos + 1)
    y = 2.0 * x**3 - 3.0 * x**2 + 4.0 * x - 1.0

    resultado = regra_simpson(x, y)

    assert isinstance(resultado, float)
    assert math.isclose(resultado, 6.0, abs_tol=1e-12)


def test_regra_simpson_um_subintervalo_fallback_trapezio() -> None:
    """Com apenas 1 subintervalo (2 pontos), recorre à Regra do Trapézio."""
    x = np.array([0.0, 2.0])
    y = np.array([1.0, 5.0])

    assert math.isclose(regra_simpson(x, y), 6.0, abs_tol=1e-12)
    acc = regra_simpson(x, y, acumulado=True)
    assert np.allclose(acc, [0.0, 6.0], atol=1e-12)


@pytest.mark.parametrize("num_subintervalos", [4, 5])
def test_regra_simpson_acumulado_cubico_e_quadratico(num_subintervalos: int) -> None:
    """Valida modo acumulado em polinômio cúbico (exato nos pontos >= 2) e consistência final."""
    x = np.linspace(0.0, 2.0, num_subintervalos + 1)
    y = 2.0 * x**3 - 3.0 * x**2 + 4.0 * x - 1.0
    primitiva_exata = 0.5 * x**4 - x**3 + 2.0 * x**2 - x

    acc = regra_simpson(x, y, acumulado=True)

    assert isinstance(acc, np.ndarray)
    assert acc.shape == x.shape
    assert acc[0] == 0.0
    # O último ponto acumulado deve coincidir com o valor discreto total (atol=1e-12)
    assert math.isclose(float(acc[-1]), float(regra_simpson(x, y)), abs_tol=1e-12)
    # Nos índices >= 2, as fórmulas 1/3 e 3/8 são exatas para grau 3 (atol=1e-12)
    assert np.allclose(acc[2:], primitiva_exata[2:], atol=1e-12)

    # Para polinômio quadrático, até mesmo acc[1] (interpolação quadrática) é exato
    y_quad = 3.0 * x**2 - 2.0 * x + 1.0
    prim_quad = x**3 - x**2 + x
    acc_quad = regra_simpson(x, y_quad, acumulado=True)
    assert np.allclose(acc_quad, prim_quad, atol=1e-12)


def test_regra_simpson_malha_nao_uniforme_erro() -> None:
    """Simpson deve rejeitar malha não uniforme."""
    with pytest.raises(ValueError, match="uniformemente"):
        regra_simpson([0.0, 0.5, 2.0], [0.0, 1.0, 4.0])


# ---------------------------------------------------------------------------
# Testes do Método da Bisseção
# ---------------------------------------------------------------------------


def test_bissecao_raiz_quadrada_de_dois() -> None:
    """Encontra raiz de f(x) = x^2 - 2 em [1, 2] com tol=1e-6."""
    f = lambda x: x**2 - 2.0
    tol = 1e-6

    raiz, iteracoes = bissecao(f, 1.0, 2.0, tol=tol, max_iter=100)

    assert math.isclose(raiz, math.sqrt(2.0), abs_tol=tol)
    assert abs(f(raiz)) <= tol or iteracoes <= 20
    assert 1 <= iteracoes <= 25


def test_bissecao_polinomio_cubico() -> None:
    """Encontra raiz de f(x) = x^3 - x - 2 em [1, 2] com tol=1e-8."""
    f = lambda x: x**3 - x - 2.0
    tol = 1e-8

    raiz, iteracoes = bissecao(f, 1.0, 2.0, tol=tol, max_iter=100)

    assert abs(f(raiz)) <= 1e-7
    assert 1 < raiz < 2
    assert iteracoes > 0


def test_bissecao_raiz_na_extremidade() -> None:
    """Quando a raiz está exatamente em 'a' ou 'b', retorna imediatamente em 0 iterações."""
    f = lambda x: x - 3.0

    raiz_esq, it_esq = bissecao(f, 3.0, 5.0)
    raiz_dir, it_dir = bissecao(f, 1.0, 3.0)

    assert (raiz_esq, it_esq) == (3.0, 0)
    assert (raiz_dir, it_dir) == (3.0, 0)


def test_bissecao_entradas_invalidas() -> None:
    """Deve lançar ValueError quando não há troca de sinal ou intervalo é inválido."""
    with pytest.raises(ValueError, match="sinal"):
        bissecao(lambda x: x**2 + 1.0, -1.0, 1.0)

    with pytest.raises(ValueError, match="a < b"):
        bissecao(lambda x: x, 2.0, 1.0)

    with pytest.raises(ValueError):
        bissecao(lambda x: x, -1.0, 1.0, tol=0.0)
