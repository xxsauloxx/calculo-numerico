"""Testes unitários para o motor estrutural de vigas (``src/viga_solver.py``).

Valida reações de apoio, diagramas de esforço cortante e momento fletor,
localização de extremos via bisseção e linha elástica via diferenças finitas
contra soluções analíticas clássicas da Resistência dos Materiais.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.viga_solver import (
    Apoio,
    CargaDistribuida,
    CargaPontual,
    MomentoConcentrado,
    TipoApoio,
    carga_expressao,
    carga_linear,
    carga_parcial,
    carga_uniforme,
    resolver_viga,
    resolver_viga_geral,
    solucao_analitica_uniforme,
)


@pytest.mark.parametrize("metodo", ["simpson", "trapezios"])
def test_viga_biapoiada_carga_uniforme_analitico(metodo: str) -> None:
    """Biapoiada com carga uniforme q0: R_A=R_B=q0*L/2, M_max=q0*L^2/8, flecha=5q0L^4/(384EI)."""
    L = 6.0
    EI = 10_000.0
    q0 = 15.0
    apoios = [
        Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
        Apoio(L, TipoApoio.PRIMEIRO_GENERO),
    ]

    res = resolver_viga(
        comprimento=L,
        rigidez_ei=EI,
        carga_distribuida=carga_uniforme(q0),
        apoios=apoios,
        num_pontos=101,
        metodo_integracao=metodo,
    )
    analitico = solucao_analitica_uniforme("biapoiada", L, EI, q0)

    # Reações e momento de engaste nulo (tolerância relativa: 1e-4)
    assert math.isclose(res.reacoes["R_A"], analitico["R_A"], rel_tol=1e-4)
    assert math.isclose(res.reacoes["R_B"], analitico["R_B"], rel_tol=1e-4)
    assert math.isclose(res.reacoes["M_A"], 0.0, abs_tol=1e-10)

    # Momento máximo positivo e localização de V(x)=0 no meio do vão
    assert math.isclose(
        res.momento_max_positivo, analitico["M_max_positivo"], rel_tol=1e-4
    )
    assert math.isclose(res.x_momento_max_positivo, L / 2.0, abs_tol=1e-5)

    # Condições de contorno da flecha e flecha máxima (MDF O(h^2): rel_tol=1e-3)
    assert math.isclose(res.deflexao[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.deflexao[-1], 0.0, abs_tol=1e-12)
    assert res.deflexao[50] < 0.0
    assert math.isclose(res.flecha_max, analitico["flecha_max"], rel_tol=1e-3)


@pytest.mark.parametrize("metodo", ["simpson", "trapezios"])
def test_viga_em_balanco_carga_uniforme_analitico(metodo: str) -> None:
    """Em balanço (engastada-livre) com carga uniforme: R_A=q0*L, M_A=-q0*L^2/2, flecha=q0*L^4/(8EI)."""
    L = 4.0
    EI = 8_000.0
    q0 = 12.0
    apoios = [Apoio(0.0, TipoApoio.TERCEIRO_GENERO)]

    res = resolver_viga(
        comprimento=L,
        rigidez_ei=EI,
        carga_distribuida=carga_uniforme(q0),
        apoios=apoios,
        num_pontos=101,
        metodo_integracao=metodo,
    )
    analitico = solucao_analitica_uniforme("balanco", L, EI, q0)

    assert math.isclose(res.reacoes["R_A"], analitico["R_A"], rel_tol=1e-4)
    assert math.isclose(res.reacoes["R_B"], 0.0, abs_tol=1e-10)
    assert math.isclose(res.reacoes["M_A"], analitico["M_A"], rel_tol=1e-4)

    # Momento máximo em módulo ocorre no engaste (x = 0) e cortante/momento zeram na ponta livre
    assert math.isclose(abs(res.momento_max_abs), analitico["M_max_abs"], rel_tol=1e-4)
    assert math.isclose(res.cortante[-1], 0.0, abs_tol=1e-10)
    assert math.isclose(res.momento[-1], 0.0, abs_tol=1e-10)

    # Flecha máxima ocorre na extremidade livre (x = L); MDF O(h^2): rel_tol=1e-3
    assert math.isclose(res.deflexao[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.x_flecha_max, L, abs_tol=1e-12)
    assert math.isclose(res.flecha_max, analitico["flecha_max"], rel_tol=1e-3)


@pytest.mark.parametrize("metodo", ["simpson", "trapezios"])
def test_viga_engastada_apoiada_hiperestatica_analitico(metodo: str) -> None:
    """Engastada-apoiada com carga uniforme: R_A=5q0L/8, R_B=3q0L/8, M_A=-q0L^2/8."""
    L = 8.0
    EI = 12_000.0
    q0 = 10.0
    apoios = [
        Apoio(0.0, TipoApoio.TERCEIRO_GENERO),
        Apoio(L, TipoApoio.PRIMEIRO_GENERO),
    ]

    res = resolver_viga(
        comprimento=L,
        rigidez_ei=EI,
        carga_distribuida=carga_uniforme(q0),
        apoios=apoios,
        num_pontos=121,
        metodo_integracao=metodo,
    )
    analitico = solucao_analitica_uniforme("engastada_apoiada", L, EI, q0)

    # Reações hiperestáticas obtidas acoplando MDF + Gauss (rel_tol=1e-3)
    assert math.isclose(res.reacoes["R_A"], analitico["R_A"], rel_tol=1e-3)
    assert math.isclose(res.reacoes["R_B"], analitico["R_B"], rel_tol=1e-3)
    assert math.isclose(res.reacoes["M_A"], analitico["M_A"], rel_tol=1e-3)

    # Pico positivo do momento fletor ocorre em x = 5L/8 onde V(x)=0 (via bisseção)
    assert math.isclose(
        res.momento_max_positivo, analitico["M_max_positivo"], rel_tol=1e-3
    )
    assert math.isclose(res.x_momento_max_positivo, 5.0 * L / 8.0, rel_tol=1e-3)
    assert len(res.raizes_cortante) >= 1

    # Condições de contorno e flecha máxima (rel_tol=1e-3)
    assert math.isclose(res.deflexao[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.deflexao[-1], 0.0, abs_tol=1e-12)
    assert math.isclose(res.flecha_max, analitico["flecha_max"], rel_tol=1e-3)


def test_viga_biapoiada_bissecao_com_raiz_fora_dos_nos() -> None:
    """Verifica que a bisseção localiza V(x)=0 mesmo quando não coincide com nó da malha."""
    L = 5.0
    EI = 10_000.0
    q0 = 20.0
    # Com num_pontos=100 (99 subintervalos), L/2=2.5 fica entre nós da malha
    res = resolver_viga(
        comprimento=L,
        rigidez_ei=EI,
        carga_distribuida=carga_uniforme(q0),
        apoios=[
            Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(L, TipoApoio.PRIMEIRO_GENERO),
        ],
        num_pontos=100,
        metodo_integracao="simpson",
    )

    assert len(res.raizes_cortante) == 1
    x_zero, iters = res.raizes_cortante[0]
    assert iters >= 1
    assert math.isclose(x_zero, L / 2.0, abs_tol=1e-5)
    assert math.isclose(res.momento_max_positivo, q0 * L**2 / 8.0, rel_tol=1e-5)


def test_cargas_linear_parcial_e_expressao() -> None:
    """Valida cargas triangular, parcial centrada e expressão personalizada segura."""
    L = 6.0
    EI = 10_000.0
    apoios = [
        Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
        Apoio(L, TipoApoio.PRIMEIRO_GENERO),
    ]

    # 1. Carga triangular q(x) = 18 * (x / L): R_A = q_fim*L/6 = 18, R_B = q_fim*L/3 = 36
    res_tri = resolver_viga(
        L, EI, carga_linear(0.0, 18.0, L), apoios, num_pontos=101, metodo_integracao="simpson"
    )
    assert math.isclose(res_tri.reacoes["R_A"], 18.0, rel_tol=1e-4)
    assert math.isclose(res_tri.reacoes["R_B"], 36.0, rel_tol=1e-4)

    # 2. Carga parcial simétrica q0=12 em [L/4, 3L/4]: carga total = 12 * (L/2) = 36 -> R_A = R_B = 18
    res_parc = resolver_viga(
        L, EI, carga_parcial(12.0, L / 4.0, 3.0 * L / 4.0), apoios, num_pontos=201, metodo_integracao="trapezios"
    )
    assert math.isclose(res_parc.reacoes["R_A"], 18.0, rel_tol=1e-2)
    assert math.isclose(res_parc.reacoes["R_B"], 18.0, rel_tol=1e-2)

    # 3. Expressão senoidal q(x) = 10 * sin(pi * x / L): integral = 20*L/pi, R_A = R_B = 10*L/pi
    q_expr = carga_expressao("10 * sin(pi * x / 6)")
    res_expr = resolver_viga(
        L, EI, q_expr, apoios, num_pontos=101, metodo_integracao="simpson"
    )
    reacao_esperada = 10.0 * L / math.pi
    assert math.isclose(res_expr.reacoes["R_A"], reacao_esperada, rel_tol=1e-4)
    assert math.isclose(res_expr.reacoes["R_B"], reacao_esperada, rel_tol=1e-4)


def test_validacoes_de_entrada_e_seguranca_expressao() -> None:
    """Garante rejeição de expressões inseguras e configurações inválidas."""
    with pytest.raises(ValueError):
        carga_expressao("__import__('os').system('echo erro')")

    with pytest.raises(ValueError):
        carga_expressao("open('arquivo.txt')")

    with pytest.raises(ValueError):
        resolver_viga(
            comprimento=6.0,
            rigidez_ei=10_000.0,
            carga_distribuida=carga_uniforme(10.0),
            apoios=[Apoio(0.0, TipoApoio.PRIMEIRO_GENERO)],
        )


# ---------------------------------------------------------------------------
# Testes do Solver Geral por Elementos Finitos 1D (Viga Gerber e Cargas Múltiplas)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metodo", ["simpson", "trapezios"])
def test_viga_geral_balanco_duplo(metodo: str) -> None:
    """Viga com balanço nas duas extremidades (L=10 m, apoios em x=2 m e x=8 m)."""
    L = 10.0
    EI = 10_000.0
    q0 = 10.0

    res = resolver_viga_geral(
        comprimento=L,
        rigidez_ei=EI,
        apoios=[
            Apoio(2.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(8.0, TipoApoio.PRIMEIRO_GENERO),
        ],
        cargas_distribuidas=[CargaDistribuida(0.0, L, q0, q0)],
        metodo_integracao=metodo,
    )

    # Carga total = 100 kN simétrica -> R_1 = R_2 = 50 kN (tolerância relativa: 1e-4)
    assert len(res.reacoes_apoios) == 2
    assert math.isclose(res.reacoes_apoios[0].r_y, 50.0, rel_tol=1e-4)
    assert math.isclose(res.reacoes_apoios[1].r_y, 50.0, rel_tol=1e-4)

    # Momento nos apoios devido aos balanços de 2 m: M = -q0*a^2/2 = -20 kN·m
    idx_a1 = int(np.argmin(np.abs(res.x - 2.0)))
    idx_a2 = int(np.argmin(np.abs(res.x - 8.0)))
    assert math.isclose(float(res.momento[idx_a1]), -20.0, abs_tol=1e-3)
    assert math.isclose(float(res.momento[idx_a2]), -20.0, abs_tol=1e-3)

    # Momento positivo máximo no centro do vão (x = 5 m): M = -20 + q0*6^2/8 = +25 kN·m
    assert math.isclose(res.momento_max_positivo, 25.0, rel_tol=1e-3)
    assert math.isclose(res.x_momento_max_positivo, 5.0, abs_tol=1e-4)


@pytest.mark.parametrize("metodo", ["simpson", "trapezios"])
def test_viga_geral_gerber_tres_apoios_uma_rotula(metodo: str) -> None:
    """Viga Gerber clássica: apoios em 0, 6 e 10 m, rótula em 8 m, q0 = 10 kN/m."""
    L = 10.0
    EI = 15_000.0
    q0 = 10.0

    # Trecho direito [8, 10] (comprimento 2 m): R_C = q0*2/2 = 10 kN; força na rótula = 10 kN.
    # Trecho esquerdo [0, 8]: equilíbrio em torno de x=0 -> 6*R_B = 10*8*4 + 10*8 = 400 -> R_B = 200/3 kN.
    # R_A = 10*8 + 10 - 200/3 = 70/3 kN; M(6) = -q0*2^2/2 - 10*2 = -40 kN·m; M(8) = 0.
    res = resolver_viga_geral(
        comprimento=L,
        rigidez_ei=EI,
        apoios=[
            Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(6.0, TipoApoio.PRIMEIRO_GENERO),
            Apoio(10.0, TipoApoio.PRIMEIRO_GENERO),
        ],
        rotulas=[8.0],
        cargas_distribuidas=[CargaDistribuida(0.0, L, q0, q0)],
        metodo_integracao=metodo,
    )

    assert math.isclose(res.reacoes_apoios[0].r_y, 70.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(res.reacoes_apoios[1].r_y, 200.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(res.reacoes_apoios[2].r_y, 10.0, rel_tol=1e-4)

    # Garante momento fletor nulo na rótula (x = 8 m) e pico negativo de -40 kN·m em x = 6 m
    indices_rotula = np.where(np.isclose(res.x, 8.0, atol=1e-7))[0]
    assert len(indices_rotula) >= 1
    assert np.allclose(res.momento[indices_rotula], 0.0, atol=1e-4)

    indices_apoio_b = np.where(np.isclose(res.x, 6.0, atol=1e-7))[0]
    assert math.isclose(float(res.momento[indices_apoio_b[0]]), -40.0, abs_tol=1e-2)


def test_viga_geral_carga_pontual_e_distribuida_parcial() -> None:
    """Combina força pontual P=20 kN em x=2 m com carga distribuída q=10 kN/m em [4, 8]."""
    L = 8.0
    EI = 10_000.0

    # Equilíbrio em x=0: 8*R_B = 20*2 + (10*4)*6 = 280 -> R_B = 35 kN, R_A = 60 - 35 = 25 kN.
    # Cortante: [0,2) -> +25; [2,4) -> +5; [4,8] -> 5 - 10*(x-4) => V(x)=0 em x = 4.5 m.
    # Momento em x=4.5: M(4) + area[4, 4.5] = (25*2 + 5*2) + 0.5*5*0.5 = 60 + 1.25 = 61.25 kN·m.
    res = resolver_viga_geral(
        comprimento=L,
        rigidez_ei=EI,
        apoios=[
            Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(L, TipoApoio.PRIMEIRO_GENERO),
        ],
        cargas_pontuais=[CargaPontual(2.0, 20.0)],
        cargas_distribuidas=[CargaDistribuida(4.0, 8.0, 10.0, 10.0)],
        metodo_integracao="simpson",
    )

    assert math.isclose(res.reacoes_apoios[0].r_y, 25.0, rel_tol=1e-4)
    assert math.isclose(res.reacoes_apoios[1].r_y, 35.0, rel_tol=1e-4)
    assert math.isclose(res.momento_max_positivo, 61.25, rel_tol=1e-3)
    assert math.isclose(res.x_momento_max_positivo, 4.5, abs_tol=1e-4)
    assert any(math.isclose(xz, 4.5, abs_tol=1e-4) for xz, _ in res.raizes_cortante)


def test_viga_geral_momento_concentrado_e_instabilidade() -> None:
    """Valida momento concentrado e detecção de estrutura hipostática/mecanismo."""
    # Momento anti-horário M0 = 24 kN·m em x = 0 numa biapoiada de L = 6 m -> R_A = 4, R_B = -4
    res = resolver_viga_geral(
        comprimento=6.0,
        rigidez_ei=10_000.0,
        apoios=[
            Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(6.0, TipoApoio.PRIMEIRO_GENERO),
        ],
        momentos_concentrados=[MomentoConcentrado(0.0, 24.0)],
    )
    assert math.isclose(res.reacoes_apoios[0].r_y, 4.0, abs_tol=1e-4)
    assert math.isclose(res.reacoes_apoios[1].r_y, -4.0, abs_tol=1e-4)

    # Estrutura hipostática (apenas 1 apoio de 1º gênero -> mecanismo de corpo rígido)
    with pytest.raises(ValueError, match="instável"):
        resolver_viga_geral(
            comprimento=6.0,
            rigidez_ei=10_000.0,
            apoios=[Apoio(0.0, TipoApoio.PRIMEIRO_GENERO)],
            cargas_pontuais=[CargaPontual(3.0, 10.0)],
        )

    # Viga biapoiada com rótula interna vira mecanismo (3 graus de liberdade, 2 apoios)
    with pytest.raises(ValueError, match="instável"):
        resolver_viga_geral(
            comprimento=6.0,
            rigidez_ei=10_000.0,
            apoios=[
                Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
                Apoio(6.0, TipoApoio.PRIMEIRO_GENERO),
            ],
            rotulas=[3.0],
            cargas_pontuais=[CargaPontual(3.0, 10.0)],
        )
