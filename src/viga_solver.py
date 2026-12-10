"""Módulo de modelagem estrutural e resolução numérica de vigas.

Modela vigas submetidas a carregamentos distribuídos e calcula reações de
apoio, esforço cortante ``V(x)``, momento fletor ``M(x)`` e linha elástica
``y(x)`` utilizando exclusivamente os métodos numéricos implementados em
``src.metodos_numericos``.

Convenções de Engenharia e Unidades (Sistema Internacional - SI)
----------------------------------------------------------------
- Comprimento da viga ``L``: metros (``m``).
- Carga distribuída ``q(x)``: ``kN/m``, adotada **positiva para baixo**.
- Rigidez à flexão ``EI``: ``kN*m^2``.
- Esforço cortante ``V(x)``: ``kN`` (convenção padrão da Resistência dos Materiais).
- Momento fletor ``M(x)``: ``kN*m`` (momento positivo traciona as fibras inferiores).
- Deslocamento vertical ``y(x)``: metros (``m``), obtido via ``EI * y''(x) = M(x)``
  (deslocamento negativo indica flecha para baixo).

Condições de Contorno dos Apoios
--------------------------------
- **1º gênero (apoio móvel / rolete):**
  Restringe apenas o deslocamento vertical (``y = 0``, ``R_y != 0``).
- **2º gênero (apoio fixo / pino):**
  Restringe deslocamentos vertical e horizontal (``y = 0``, ``R_y != 0``,
  ``R_x = 0`` na ausência de cargas axiais).
- **3º gênero (engaste):**
  Restringe deslocamentos e rotação (``y = 0``, ``y' = 0``, ``R_y != 0``,
  ``M_reacao != 0``).
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

from src.metodos_numericos import (
    bissecao,
    eliminacao_gauss,
    regra_simpson,
    regra_trapezios,
)


class TipoApoio(str, Enum):
    """Classificação dos apoios estruturais conforme graus de liberdade restringidos."""

    PRIMEIRO_GENERO = "1_genero"
    SEGUNDO_GENERO = "2_genero"
    TERCEIRO_GENERO = "3_genero"


@dataclass(frozen=True)
class Apoio:
    """Representa um apoio posicionado ao longo do eixo longitudinal da viga.

    Atributos
    ---------
    posicao : float
        Coordenada longitudinal ``x`` do apoio em metros (``0 <= x <= L``).
    tipo : TipoApoio
        Tipo do apoio (1º, 2º ou 3º gênero).
    """

    posicao: float
    tipo: TipoApoio


@dataclass
class ResultadoViga:
    """Estrutura de dados com os diagramas, reações e extremos da viga.

    Atributos
    ---------
    x : np.ndarray
        Malha discreta ao longo do comprimento da viga (``m``).
    carga : np.ndarray
        Valores da carga distribuída ``q(x)`` ao longo da viga (``kN/m``).
    cortante : np.ndarray
        Diagrama de esforço cortante ``V(x)`` (``kN``).
    momento : np.ndarray
        Diagrama de momento fletor ``M(x)`` (``kN*m``).
    deflexao : np.ndarray
        Linha elástica ``y(x)`` (``m``), negativa para baixo.
    reacoes : dict[str, float]
        Dicionário com ``R_A`` (``kN``), ``R_B`` (``kN``) e ``M_A`` (``kN*m``).
    cortante_max_abs : float
        Valor do esforço cortante máximo em módulo (com sinal original, ``kN``).
    x_cortante_max_abs : float
        Posição ``x`` onde ocorre ``|V|_max`` (``m``).
    momento_max_abs : float
        Valor do momento fletor máximo em módulo (com sinal original, ``kN*m``).
    x_momento_max_abs : float
        Posição ``x`` onde ocorre ``|M|_max`` (``m``).
    momento_max_positivo : float
        Maior momento fletor positivo ou nulo encontrado na viga (``kN*m``).
    x_momento_max_positivo : float
        Posição ``x`` onde ocorre ``momento_max_positivo`` (``m``).
    raizes_cortante : list[tuple[float, int]]
        Lista de ``(x_zero, iteracoes)`` onde ``V(x) = 0`` via bisseção.
    flecha_max : float
        Deslocamento vertical máximo em módulo ``max(|y(x)|)`` (``m``).
    x_flecha_max : float
        Posição ``x`` onde ocorre a flecha máxima (``m``).
    metodo_integracao : str
        Método de integração utilizado (``"trapezios"`` ou ``"simpson"``).
    tipo_viga : str
        Vinculação identificada (``"biapoiada"``, ``"balanco"`` ou
        ``"engastada_apoiada"``).
    """

    x: np.ndarray
    carga: np.ndarray
    cortante: np.ndarray
    momento: np.ndarray
    deflexao: np.ndarray
    reacoes: dict[str, float]
    cortante_max_abs: float
    x_cortante_max_abs: float
    momento_max_abs: float
    x_momento_max_abs: float
    momento_max_positivo: float
    x_momento_max_positivo: float
    raizes_cortante: list[tuple[float, int]]
    flecha_max: float
    x_flecha_max: float
    metodo_integracao: str
    tipo_viga: str


# ---------------------------------------------------------------------------
# Fábricas de carregamento distribuído q(x) (positiva para baixo, em kN/m)
# ---------------------------------------------------------------------------


def carga_uniforme(q0: float) -> Callable[[float], float]:
    """Cria função de carga distribuída uniforme constante ``q(x) = q0`` (kN/m)."""
    valor = float(q0)

    def _q(_x: float) -> float:
        return valor

    return _q


def carga_linear(
    q_inicio: float,
    q_fim: float,
    comprimento: float,
) -> Callable[[float], float]:
    """Cria função de carga distribuída linear (triangular ou trapezoidal).

    Varia linearmente de ``q_inicio`` em ``x = 0`` até ``q_fim`` em ``x = L``.
    """
    if comprimento <= 0.0:
        raise ValueError("O comprimento da viga deve ser estritamente positivo.")

    q0 = float(q_inicio)
    q1 = float(q_fim)
    comp = float(comprimento)

    def _q(x: float) -> float:
        return q0 + (q1 - q0) * (float(x) / comp)

    return _q


def carga_parcial(
    q0: float,
    a: float,
    b: float,
    q_fim: float | None = None,
) -> Callable[[float], float]:
    """Cria função de carga distribuída aplicada apenas no trecho ``[a, b]``.

    Se ``q_fim`` for ``None``, a carga no trecho é uniforme igual a ``q0``.
    Caso contrário, varia linearmente de ``q0`` em ``x = a`` até ``q_fim`` em ``x = b``.
    """
    inicio = float(a)
    fim = float(b)
    if inicio < 0.0 or fim <= inicio:
        raise ValueError("O trecho parcial [a, b] deve satisfazer 0 <= a < b.")

    q_a = float(q0)
    q_b = q_a if q_fim is None else float(q_fim)
    extensao = fim - inicio

    def _q(x: float) -> float:
        xi = float(x)
        if inicio <= xi <= fim:
            return q_a + (q_b - q_a) * ((xi - inicio) / extensao)
        return 0.0

    return _q


_FUNCOES_MATEMATICAS_SEGURAS: dict[str, Callable[..., float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
}

_CONSTANTES_MATEMATICAS_SEGURAS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_OPERADORES_BINARIOS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
    ast.Mod: lambda a, b: a % b,
}

_OPERADORES_UNARIOS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _avaliar_no_ast(no: ast.AST, valor_x: float) -> float:
    """Avalia recursivamente apenas nós matemáticos permitidos de uma expressão AST."""
    if isinstance(no, ast.Expression):
        return _avaliar_no_ast(no.body, valor_x)

    if isinstance(no, ast.Constant):
        if isinstance(no.value, (int, float)) and not isinstance(no.value, bool):
            return float(no.value)
        raise ValueError("A expressão contém constante não numérica não permitida.")

    if isinstance(no, ast.Name):
        if no.id == "x":
            return valor_x
        if no.id in _CONSTANTES_MATEMATICAS_SEGURAS:
            return _CONSTANTES_MATEMATICAS_SEGURAS[no.id]
        raise ValueError(f"Identificador não permitido na expressão: '{no.id}'.")

    if isinstance(no, ast.BinOp):
        op_fn = _OPERADORES_BINARIOS.get(type(no.op))
        if op_fn is None:
            raise ValueError("Operador binário não permitido na expressão.")
        esq = _avaliar_no_ast(no.left, valor_x)
        dir_ = _avaliar_no_ast(no.right, valor_x)
        return float(op_fn(esq, dir_))

    if isinstance(no, ast.UnaryOp):
        op_fn = _OPERADORES_UNARIOS.get(type(no.op))
        if op_fn is None:
            raise ValueError("Operador unário não permitido na expressão.")
        return float(op_fn(_avaliar_no_ast(no.operand, valor_x)))

    if isinstance(no, ast.Call):
        if (
            not isinstance(no.func, ast.Name)
            or no.func.id not in _FUNCOES_MATEMATICAS_SEGURAS
            or no.keywords
        ):
            raise ValueError("Chamada de função não permitida na expressão.")
        func = _FUNCOES_MATEMATICAS_SEGURAS[no.func.id]
        args = [_avaliar_no_ast(arg, valor_x) for arg in no.args]
        if len(args) != 1:
            raise ValueError(
                f"A função '{no.func.id}' espera exatamente 1 argumento."
            )
        return float(func(args[0]))

    raise ValueError("Construção sintática não permitida na expressão de carga.")


def carga_expressao(expressao: str) -> Callable[[float], float]:
    """Cria função de carga distribuída ``q(x)`` a partir de expressão matemática segura.

    Permite a variável ``x``, constantes ``pi`` e ``e``, operações aritméticas
    básicas (``+``, ``-``, ``*``, ``/``, ``**``, ``%``) e funções matemáticas
    (``sin``, ``cos``, ``tan``, ``exp``, ``log``, ``sqrt``, ``abs``).
    """
    texto = expressao.strip()
    if not texto:
        raise ValueError("A expressão de carga não pode estar vazia.")

    try:
        arvore = ast.parse(texto, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxe inválida na expressão de carga: {exc.msg}") from exc

    # Valida imediatamente em x = 0.5 para detectar identificadores ou chamadas inválidas
    _avaliar_no_ast(arvore, 0.5)

    def _q(x: float) -> float:
        return _avaliar_no_ast(arvore, float(x))

    return _q


# ---------------------------------------------------------------------------
# Auxiliares internos de vinculação, integração, diferenças finitas e bisseção
# ---------------------------------------------------------------------------


def _identificar_tipo_viga(apoios: list[Apoio], comprimento: float) -> str:
    """Valida e classifica a vinculação da viga a partir dos apoios fornecidos."""
    if not apoios:
        raise ValueError("É necessário informar ao menos um apoio para a viga.")

    tol_pos = 1e-6 * max(1.0, comprimento)
    ordenados = sorted(apoios, key=lambda a: a.posicao)

    for apoio in ordenados:
        if apoio.posicao < -tol_pos or apoio.posicao > comprimento + tol_pos:
            raise ValueError(
                f"Apoio fora do domínio da viga [0, {comprimento}]: x={apoio.posicao}."
            )

    if len(ordenados) == 1:
        a0 = ordenados[0]
        if (
            a0.tipo == TipoApoio.TERCEIRO_GENERO
            and abs(a0.posicao) <= tol_pos
        ):
            return "balanco"
        raise ValueError(
            "Para viga com apenas um apoio, é exigido um engaste (3º gênero) em x = 0."
        )

    if len(ordenados) == 2:
        a0, a1 = ordenados[0], ordenados[1]
        nas_extremidades = (
            abs(a0.posicao) <= tol_pos
            and abs(a1.posicao - comprimento) <= tol_pos
        )
        if not nas_extremidades:
            raise ValueError(
                "Os apoios devem estar localizados nas extremidades x = 0 e x = L."
            )

        tipos_simples = {TipoApoio.PRIMEIRO_GENERO, TipoApoio.SEGUNDO_GENERO}
        if a0.tipo in tipos_simples and a1.tipo in tipos_simples:
            return "biapoiada"
        if a0.tipo == TipoApoio.TERCEIRO_GENERO and a1.tipo in tipos_simples:
            return "engastada_apoiada"

    raise ValueError(
        "Configuração de apoios não suportada. Utilize: biapoiada (2º e 1º gênero), "
        "em balanço (3º gênero em x=0) ou engastada-apoiada (3º gênero em x=0 e 1º gênero em x=L)."
    )


def _integrar(
    x: np.ndarray,
    y: np.ndarray,
    metodo_integracao: str,
    acumulado: bool,
) -> float | np.ndarray:
    """Seleciona e executa a integração numérica implementada manualmente."""
    if metodo_integracao == "trapezios":
        return regra_trapezios(x, y, acumulado=acumulado)
    if metodo_integracao == "simpson":
        return regra_simpson(x, y, acumulado=acumulado)
    raise ValueError(
        f"Método de integração '{metodo_integracao}' inválido. Use 'trapezios' ou 'simpson'."
    )


def _resolver_deflexao_biapoiada(momento: np.ndarray, h: float, rigidez_ei: float) -> np.ndarray:
    """Resolve EI * y''(x) = M(x) para viga biapoiada (y(0) = 0, y(L) = 0)."""
    n_nos = momento.shape[0]
    n_incognitas = n_nos - 2  # Nós internos 1 .. N-1
    matriz = np.zeros((n_incognitas, n_incognitas), dtype=float)
    rhs = np.zeros(n_incognitas, dtype=float)
    inv_h2 = 1.0 / (h * h)

    for idx in range(n_incognitas):
        no = idx + 1
        matriz[idx, idx] = -2.0 * inv_h2
        if idx > 0:
            matriz[idx, idx - 1] = inv_h2
        if idx < n_incognitas - 1:
            matriz[idx, idx + 1] = inv_h2
        rhs[idx] = momento[no]

    z_internos = eliminacao_gauss(matriz, rhs)
    y = np.zeros(n_nos, dtype=float)
    y[1:-1] = z_internos / rigidez_ei
    return y


def _resolver_deflexao_balanco(momento: np.ndarray, h: float, rigidez_ei: float) -> np.ndarray:
    """Resolve EI * y''(x) = M(x) para viga em balanço (y(0) = 0, y'(0) = 0)."""
    n_nos = momento.shape[0]
    n_incognitas = n_nos - 1  # Nós 1 .. N (z_0 = 0 e ponto fantasma z_{-1} = z_1)
    matriz = np.zeros((n_incognitas, n_incognitas), dtype=float)
    rhs = np.zeros(n_incognitas, dtype=float)
    inv_h2 = 1.0 / (h * h)

    # Linha 0 corresponde à EDO no engaste (no = 0): (z_{-1} - 2*z_0 + z_1)/h^2 = M_0 -> 2*z_1/h^2 = M_0
    matriz[0, 0] = 2.0 * inv_h2
    rhs[0] = momento[0]

    # Linhas seguintes correspondem aos nós 1 .. N-1 (para j = 1 .. n_incognitas - 1)
    for j in range(1, n_incognitas):
        no = j
        idx_z = j - 1  # z_1 está na coluna 0, logo z_no está na coluna j - 1
        matriz[j, idx_z] = -2.0 * inv_h2
        if idx_z > 0:
            matriz[j, idx_z - 1] = inv_h2
        matriz[j, idx_z + 1] = inv_h2
        rhs[j] = momento[no]

    z = eliminacao_gauss(matriz, rhs)
    y = np.zeros(n_nos, dtype=float)
    y[1:] = z / rigidez_ei
    return y


def _resolver_hiperestatica_engastada_apoiada(
    x: np.ndarray,
    momento_balanco: np.ndarray,
    h: float,
    comprimento: float,
    rigidez_ei: float,
) -> tuple[np.ndarray, float]:
    """Resolve simultaneamente a linha elástica e R_B da viga engastada-apoiada.

    Aplica diferenças finitas centradas em ``EI * y''(x) = M_bal(x) + R_B * (L - x)``
    com as condições de contorno ``y(0) = 0``, ``y'(0) = 0`` (``z_{-1} = z_1``) e
    ``y(L) = 0`` (``z_N = 0``), resolvendo o sistema acoplado via ``eliminacao_gauss``.
    """
    n_nos = x.shape[0]
    n_internos = n_nos - 2  # z_1 .. z_{N-1}
    n_sistema = n_internos + 1  # z_1 .. z_{N-1} + R_B
    col_rb = n_sistema - 1
    inv_h2 = 1.0 / (h * h)

    matriz = np.zeros((n_sistema, n_sistema), dtype=float)
    rhs = np.zeros(n_sistema, dtype=float)

    # Equação no nó 0 (engaste: y'(0) = 0 -> 2*z_1/h^2 - (L - x_0)*R_B = M_bal(x_0))
    matriz[0, 0] = 2.0 * inv_h2
    matriz[0, col_rb] = -(comprimento - x[0])
    rhs[0] = momento_balanco[0]

    # Equações nos nós internos 1 .. N-1 (linhas j = 1 .. n_internos)
    for no in range(1, n_nos - 1):
        linha = no
        idx_z = no - 1
        matriz[linha, idx_z] = -2.0 * inv_h2
        if idx_z > 0:
            matriz[linha, idx_z - 1] = inv_h2
        if idx_z < n_internos - 1:
            matriz[linha, idx_z + 1] = inv_h2
        matriz[linha, col_rb] = -(comprimento - x[no])
        rhs[linha] = momento_balanco[no]

    solucao = eliminacao_gauss(matriz, rhs)
    y = np.zeros(n_nos, dtype=float)
    y[1:-1] = solucao[:n_internos] / rigidez_ei
    r_b = float(solucao[col_rb])
    return y, r_b


def _localizar_extremos_momento(
    x: np.ndarray,
    cortante: np.ndarray,
    momento: np.ndarray,
) -> tuple[float, float, float, float, list[tuple[float, int]]]:
    """Localiza raízes de V(x) = 0 via bisseção para obter M_max com precisão."""
    raizes: list[tuple[float, int]] = []
    candidatos: list[tuple[float, float]] = [
        (float(x[0]), float(momento[0])),
        (float(x[-1]), float(momento[-1])),
    ]

    tol_zero = 1e-12 * max(1.0, float(np.max(np.abs(cortante))))
    n_nos = x.shape[0]

    for i in range(n_nos):
        candidatos.append((float(x[i]), float(momento[i])))
        if abs(cortante[i]) <= tol_zero:
            if not raizes or abs(raizes[-1][0] - float(x[i])) > 1e-9:
                raizes.append((float(x[i]), 0))

    for i in range(n_nos - 1):
        v_esq = float(cortante[i])
        v_dir = float(cortante[i + 1])
        if v_esq * v_dir < 0.0 and abs(v_esq) > tol_zero and abs(v_dir) > tol_zero:
            x_esq = float(x[i])
            x_dir = float(x[i + 1])
            dx = x_dir - x_esq

            def _v_linear(
                xi: float,
                x0: float = x_esq,
                v0: float = v_esq,
                v1: float = v_dir,
                delta: float = dx,
            ) -> float:
                return v0 + (v1 - v0) * ((xi - x0) / delta)

            x_zero, iters = bissecao(_v_linear, x_esq, x_dir, tol=1e-6, max_iter=100)
            v_zero = _v_linear(x_zero)
            m_zero = float(momento[i]) + 0.5 * (v_esq + v_zero) * (x_zero - x_esq)
            raizes.append((x_zero, iters))
            candidatos.append((x_zero, m_zero))

    x_abs, m_abs = max(candidatos, key=lambda par: abs(par[1]))
    positivos = [par for par in candidatos if par[1] >= 0.0]
    if positivos:
        x_pos, m_pos = max(positivos, key=lambda par: par[1])
    else:
        x_pos, m_pos = float(x[0]), 0.0

    return float(m_abs), float(x_abs), float(m_pos), float(x_pos), raizes


# ---------------------------------------------------------------------------
# Função principal de resolução da viga
# ---------------------------------------------------------------------------


def resolver_viga(
    comprimento: float,
    rigidez_ei: float,
    carga_distribuida: Callable[[float], float],
    apoios: list[Apoio],
    num_pontos: int = 101,
    metodo_integracao: str = "simpson",
) -> ResultadoViga:
    """Calcula reações, diagramas de esforços e linha elástica da viga.

    Parâmetros
    ----------
    comprimento : float
        Comprimento total ``L`` da viga em metros (``L > 0``).
    rigidez_ei : float
        Rigidez à flexão ``EI`` em ``kN*m^2`` (``EI > 0``).
    carga_distribuida : Callable[[float], float]
        Função ``q(x)`` em ``kN/m`` (positiva para baixo).
    apoios : list[Apoio]
        Lista de apoios que definem a vinculação da viga.
    num_pontos : int, opcional
        Número de nós da malha discreta (``>= 5``, padrão: ``101``).
    metodo_integracao : str, opcional
        Método numérico para integrais: ``"simpson"`` ou ``"trapezios"``
        (padrão: ``"simpson"``).

    Retorna
    -------
    ResultadoViga
        Objeto com malha, diagramas, reações, máximos e raízes de ``V(x) = 0``.
    """
    if comprimento <= 0.0:
        raise ValueError("O comprimento 'L' da viga deve ser estritamente positivo.")
    if rigidez_ei <= 0.0:
        raise ValueError("A rigidez à flexão 'EI' deve ser estritamente positiva.")
    if num_pontos < 5:
        raise ValueError("A malha discreta deve ter pelo menos 5 pontos.")

    tipo_viga = _identificar_tipo_viga(apoios, comprimento)

    x = np.linspace(0.0, float(comprimento), int(num_pontos))
    h = float(x[1] - x[0])
    q = np.array([float(carga_distribuida(float(xi))) for xi in x], dtype=float)

    carga_total = float(_integrar(x, q, metodo_integracao, acumulado=False))
    momento_carga_em_a = float(
        _integrar(x, x * q, metodo_integracao, acumulado=False)
    )
    carga_acumulada = np.asarray(
        _integrar(x, q, metodo_integracao, acumulado=True), dtype=float
    )

    if tipo_viga == "biapoiada":
        # Equilíbrio estático: R_A + R_B = W ; R_B * L = M_q
        matriz_eq = [[1.0, 1.0], [0.0, float(comprimento)]]
        rhs_eq = [carga_total, momento_carga_em_a]
        reac = eliminacao_gauss(matriz_eq, rhs_eq)
        r_a, r_b = float(reac[0]), float(reac[1])
        m_a = 0.0

        cortante = r_a - carga_acumulada
        momento = m_a + np.asarray(
            _integrar(x, cortante, metodo_integracao, acumulado=True), dtype=float
        )
        deflexao = _resolver_deflexao_biapoiada(momento, h, float(rigidez_ei))

    elif tipo_viga == "balanco":
        # Equilíbrio estático no engaste em x=0: R_A = W ; M_A = -M_q
        matriz_eq = [[1.0, 0.0], [0.0, 1.0]]
        rhs_eq = [carga_total, -momento_carga_em_a]
        reac = eliminacao_gauss(matriz_eq, rhs_eq)
        r_a, m_a = float(reac[0]), float(reac[1])
        r_b = 0.0

        cortante = r_a - carga_acumulada
        momento = m_a + np.asarray(
            _integrar(x, cortante, metodo_integracao, acumulado=True), dtype=float
        )
        deflexao = _resolver_deflexao_balanco(momento, h, float(rigidez_ei))

    else:
        # Hiperestática (engastada em x=0, apoiada em x=L):
        # Usa momento auxiliar em balanço + reação incógnita R_B no sistema MDF
        cortante_balanco = carga_total - carga_acumulada
        momento_balanco = -momento_carga_em_a + np.asarray(
            _integrar(x, cortante_balanco, metodo_integracao, acumulado=True),
            dtype=float,
        )
        deflexao, r_b = _resolver_hiperestatica_engastada_apoiada(
            x, momento_balanco, h, float(comprimento), float(rigidez_ei)
        )

        # Equilíbrio para R_A e M_A a partir de R_B obtida pela linha elástica
        matriz_eq = [[1.0, 0.0], [0.0, 1.0]]
        rhs_eq = [carga_total - r_b, -momento_carga_em_a + r_b * float(comprimento)]
        reac = eliminacao_gauss(matriz_eq, rhs_eq)
        r_a, m_a = float(reac[0]), float(reac[1])

        cortante = r_a - carga_acumulada
        momento = m_a + np.asarray(
            _integrar(x, cortante, metodo_integracao, acumulado=True), dtype=float
        )

    idx_v_max = int(np.argmax(np.abs(cortante)))
    v_max_abs = float(cortante[idx_v_max])
    x_v_max_abs = float(x[idx_v_max])

    m_max_abs, x_m_max_abs, m_max_pos, x_m_max_pos, raizes_cortante = (
        _localizar_extremos_momento(x, cortante, momento)
    )

    idx_y_max = int(np.argmax(np.abs(deflexao)))
    flecha_max = float(abs(deflexao[idx_y_max]))
    x_flecha_max = float(x[idx_y_max])

    return ResultadoViga(
        x=x,
        carga=q,
        cortante=cortante,
        momento=momento,
        deflexao=deflexao,
        reacoes={"R_A": r_a, "R_B": r_b, "M_A": m_a},
        cortante_max_abs=v_max_abs,
        x_cortante_max_abs=x_v_max_abs,
        momento_max_abs=m_max_abs,
        x_momento_max_abs=x_m_max_abs,
        momento_max_positivo=m_max_pos,
        x_momento_max_positivo=x_m_max_pos,
        raizes_cortante=raizes_cortante,
        flecha_max=flecha_max,
        x_flecha_max=x_flecha_max,
        metodo_integracao=metodo_integracao,
        tipo_viga=tipo_viga,
    )


def solucao_analitica_uniforme(
    tipo_viga: str,
    comprimento: float,
    rigidez_ei: float,
    q0: float,
) -> dict[str, float]:
    """Retorna os valores analíticos clássicos para carga uniforme ``q0`` (kN/m)."""
    L = float(comprimento)
    EI = float(rigidez_ei)
    q = float(q0)

    if tipo_viga == "biapoiada":
        return {
            "R_A": 0.5 * q * L,
            "R_B": 0.5 * q * L,
            "M_A": 0.0,
            "V_max_abs": 0.5 * abs(q) * L,
            "M_max_abs": abs(q) * L**2 / 8.0,
            "M_max_positivo": max(0.0, q) * L**2 / 8.0,
            "flecha_max": 5.0 * abs(q) * L**4 / (384.0 * EI),
        }

    if tipo_viga == "balanco":
        return {
            "R_A": q * L,
            "R_B": 0.0,
            "M_A": -0.5 * q * L**2,
            "V_max_abs": abs(q) * L,
            "M_max_abs": 0.5 * abs(q) * L**2,
            "M_max_positivo": 0.0 if q >= 0.0 else 0.5 * abs(q) * L**2,
            "flecha_max": abs(q) * L**4 / (8.0 * EI),
        }

    if tipo_viga == "engastada_apoiada":
        # Posição analítica da flecha máxima onde y'(x) = 0 -> 16(x/L)^2 - 30(x/L) + 12 = 0 (não trivial)
        # Equação: y'(x) = q / (48*EI) * x * (8*x^2 - 15*L*x + 6*L^2) = 0 -> x* = (15 - sqrt(33))/16 * L
        x_star = ((15.0 - math.sqrt(33.0)) / 16.0) * L
        flecha = (
            abs(q)
            * (x_star**2)
            * (L - x_star)
            * (3.0 * L - 2.0 * x_star)
            / (48.0 * EI)
        )
        # Linha elástica analítica: y(x) = -q * x^2 * (L - x) * (3*L - 2*x) / (48 * EI)
        return {
            "R_A": 5.0 * q * L / 8.0,
            "R_B": 3.0 * q * L / 8.0,
            "M_A": -q * L**2 / 8.0,
            "V_max_abs": 5.0 * abs(q) * L / 8.0,
            "M_max_abs": abs(q) * L**2 / 8.0,
            "M_max_positivo": 9.0 * max(0.0, q) * L**2 / 128.0,
            "flecha_max": flecha,
        }

    raise ValueError(f"Tipo de viga desconhecido: '{tipo_viga}'.")


# ---------------------------------------------------------------------------
# Solver Geral por Elementos Finitos 1D (Euler-Bernoulli + Viga Gerber)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CargaPontual:
    """Representa uma força vertical concentrada aplicada em ``x = posicao``.

    Atributos
    ---------
    posicao : float
        Coordenada longitudinal ``x`` da carga em metros (``0 <= x <= L``).
    valor : float
        Intensidade em ``kN`` (positiva para baixo, negativa para cima).
    """

    posicao: float
    valor: float


@dataclass(frozen=True)
class MomentoConcentrado:
    """Representa um momento fletor externo concentrado aplicado em ``x = posicao``.

    Atributos
    ---------
    posicao : float
        Coordenada longitudinal ``x`` do momento em metros (``0 <= x <= L``).
    valor : float
        Intensidade em ``kN*m`` (positivo no sentido anti-horário).
    """

    posicao: float
    valor: float


@dataclass(frozen=True)
class CargaDistribuida:
    """Representa uma carga distribuída linear no trecho ``[x_inicio, x_fim]``.

    Atributos
    ---------
    x_inicio : float
        Posição inicial do trecho carregado em metros.
    x_fim : float
        Posição final do trecho carregado em metros (``x_fim > x_inicio``).
    q_inicio : float
        Intensidade em ``x_inicio`` em ``kN/m`` (positiva para baixo).
    q_fim : float
        Intensidade em ``x_fim`` em ``kN/m`` (positiva para baixo).
    """

    x_inicio: float
    x_fim: float
    q_inicio: float
    q_fim: float


@dataclass(frozen=True)
class ReacaoApoio:
    """Armazena as reações calculadas em um apoio específico.

    Atributos
    ---------
    posicao : float
        Coordenada longitudinal ``x`` do apoio (``m``).
    tipo : TipoApoio
        Gênero do apoio (1º, 2º ou 3º gênero).
    r_y : float
        Reação vertical em ``kN`` (positiva para cima).
    m_reacao : float
        Momento reativo no engaste em ``kN*m`` (nulo para 1º e 2º gênero).
    """

    posicao: float
    tipo: TipoApoio
    r_y: float
    m_reacao: float


@dataclass
class ResultadoVigaGeral:
    """Resultado completo do solver geral por Elementos Finitos de Viga 1D.

    Atributos
    ---------
    x : np.ndarray
        Posições longitudinais da malha de saída (``m``), incluindo nós duplos
        nas descontinuidades de esforços internos.
    carga : np.ndarray
        Carregamento distribuído total ``q(x)`` em cada ponto (``kN/m``).
    cortante : np.ndarray
        Esforço cortante ``V(x)`` (``kN``).
    momento : np.ndarray
        Momento fletor ``M(x)`` (``kN*m``).
    deflexao : np.ndarray
        Linha elástica ``y(x)`` (``m``, negativa para baixo).
    reacoes_apoios : list[ReacaoApoio]
        Reações verticais e momentos reativos de cada apoio ordenado em ``x``.
    cortante_max_abs : float
        Cortante máximo em módulo com seu sinal original (``kN``).
    x_cortante_max_abs : float
        Posição onde ocorre ``|V|_max`` (``m``).
    momento_max_abs : float
        Momento fletor máximo em módulo com seu sinal original (``kN*m``).
    x_momento_max_abs : float
        Posição onde ocorre ``|M|_max`` (``m``).
    momento_max_positivo : float
        Maior momento fletor positivo ou nulo (``kN*m``).
    x_momento_max_positivo : float
        Posição onde ocorre ``momento_max_positivo`` (``m``).
    raizes_cortante : list[tuple[float, int]]
        Raízes ``(x_zero, iteracoes)`` onde ``V(x) = 0`` via bisseção.
    flecha_max : float
        Deslocamento vertical máximo em módulo ``max(|y(x)|)`` (``m``).
    x_flecha_max : float
        Posição onde ocorre ``flecha_max`` (``m``).
    num_elementos : int
        Quantidade de elementos finitos na malha.
    num_dofs : int
        Número total de graus de liberdade globais.
    num_dofs_livres : int
        Número de graus de liberdade livres resolvidos na ``eliminacao_gauss``.
    metodo_integracao : str
        Método de integração empregado (``"simpson"`` ou ``"trapezios"``).
    """

    x: np.ndarray
    carga: np.ndarray
    cortante: np.ndarray
    momento: np.ndarray
    deflexao: np.ndarray
    reacoes_apoios: list[ReacaoApoio]
    cortante_max_abs: float
    x_cortante_max_abs: float
    momento_max_abs: float
    x_momento_max_abs: float
    momento_max_positivo: float
    x_momento_max_positivo: float
    raizes_cortante: list[tuple[float, int]]
    flecha_max: float
    x_flecha_max: float
    num_elementos: int
    num_dofs: int
    num_dofs_livres: int
    metodo_integracao: str


def _matriz_rigidez_euler_bernoulli_unitaria(le: float) -> np.ndarray:
    """Retorna a matriz local de rigidez 4x4 de Euler-Bernoulli normalizada (EI = 1)."""
    le2 = le * le
    le3 = le2 * le
    return np.array(
        [
            [12.0 / le3, 6.0 / le2, -12.0 / le3, 6.0 / le2],
            [6.0 / le2, 4.0 / le, -6.0 / le2, 2.0 / le],
            [-12.0 / le3, -6.0 / le2, 12.0 / le3, -6.0 / le2],
            [6.0 / le2, 2.0 / le, -6.0 / le2, 4.0 / le],
        ],
        dtype=float,
    )


def _funcoes_forma_hermite(xi: np.ndarray, le: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Avalia as 4 funções de forma cúbicas de Hermite em ``xi = s / L_e``."""
    xi2 = xi * xi
    xi3 = xi2 * xi
    n1 = 1.0 - 3.0 * xi2 + 2.0 * xi3
    n2 = le * (xi - 2.0 * xi2 + xi3)
    n3 = 3.0 * xi2 - 2.0 * xi3
    n4 = le * (-xi2 + xi3)
    return n1, n2, n3, n4


def _carga_distribuida_no_elemento(
    s_local: np.ndarray,
    x_inicio_elem: float,
    cargas_dist: list[CargaDistribuida],
) -> np.ndarray:
    """Calcula ``q(x)`` resultante da soma das cargas distribuídas sobre o elemento."""
    q_total = np.zeros_like(s_local, dtype=float)
    x_global = x_inicio_elem + s_local
    x_fim_elem = float(x_global[-1])
    tol = 1e-9

    for cd in cargas_dist:
        # Verifica se a carga cobre o interior deste elemento (malha respeita x_inicio e x_fim)
        if cd.x_inicio <= x_inicio_elem + tol and cd.x_fim >= x_fim_elem - tol:
            extensao = cd.x_fim - cd.x_inicio
            t = (x_global - cd.x_inicio) / extensao
            q_total += cd.q_inicio + (cd.q_fim - cd.q_inicio) * t

    return q_total


def _deduplicar_coordenadas(coords: list[float], tol: float = 1e-9) -> list[float]:
    """Ordena e remove coordenadas duplicadas dentro da tolerância."""
    ordenadas = sorted(coords)
    unicas: list[float] = []
    for c in ordenadas:
        if not unicas or abs(c - unicas[-1]) > tol:
            unicas.append(float(c))
    return unicas


def _localizar_indice_no(nos: np.ndarray, pos: float, tol: float = 1e-7) -> int:
    """Encontra o índice do nó correspondente à coordenada ``pos``."""
    idx = int(np.argmin(np.abs(nos - pos)))
    if abs(float(nos[idx]) - pos) > tol:
        raise ValueError(f"Coordenada {pos} não encontrada na malha de elementos finitos.")
    return idx


def resolver_viga_geral(
    comprimento: float,
    rigidez_ei: float,
    apoios: list[Apoio],
    rotulas: list[float] | None = None,
    cargas_pontuais: list[CargaPontual] | None = None,
    cargas_distribuidas: list[CargaDistribuida] | None = None,
    momentos_concentrados: list[MomentoConcentrado] | None = None,
    metodo_integracao: str = "simpson",
    min_elementos: int = 24,
) -> ResultadoVigaGeral:
    """Resolve vigas gerais (isostáticas, hiperestáticas ou Gerber) via MEF 1D.

    Monta a matriz global de rigidez ``K`` de Euler-Bernoulli e o vetor de
    forças nodais equivalentes ``F``, aplicando apoios de 1º, 2º e 3º gênero
    em qualquer posição e rótulas internas (Viga Gerber) por desacoplamento
    das rotações nodais. Resolve ``K * u = F`` exclusivamente com
    ``eliminacao_gauss`` e integra cargas/diagramas com ``regra_simpson`` ou
    ``regra_trapezios``.
    """
    if comprimento <= 0.0:
        raise ValueError("O comprimento 'L' da viga deve ser estritamente positivo.")
    if rigidez_ei <= 0.0:
        raise ValueError("A rigidez à flexão 'EI' deve ser estritamente positiva.")
    if metodo_integracao not in {"simpson", "trapezios"}:
        raise ValueError("Método de integração inválido. Use 'simpson' ou 'trapezios'.")
    if not apoios:
        raise ValueError(
            "Estrutura instável: adicione ao menos um apoio (1º, 2º ou 3º gênero)."
        )

    lista_rotulas = list(rotulas or [])
    lista_pontuais = list(cargas_pontuais or [])
    lista_dist = list(cargas_distribuidas or [])
    lista_momentos = list(momentos_concentrados or [])

    tol_pos = 1e-6 * max(1.0, comprimento)
    apoios_ordenados = sorted(apoios, key=lambda a: a.posicao)

    for i, apoio in enumerate(apoios_ordenados):
        if apoio.posicao < -tol_pos or apoio.posicao > comprimento + tol_pos:
            raise ValueError(
                f"Apoio fora do comprimento [0, {comprimento}]: x = {apoio.posicao:.3f} m."
            )
        if i > 0 and abs(apoio.posicao - apoios_ordenados[i - 1].posicao) <= 1e-6:
            raise ValueError(
                f"Existem dois apoios sobrepostos na posição x = {apoio.posicao:.3f} m."
            )

    for xr in lista_rotulas:
        if xr <= tol_pos or xr >= comprimento - tol_pos:
            raise ValueError(
                f"Rótula Gerber deve estar no interior da viga (0 < x < L): x = {xr:.3f} m."
            )
        for apoio in apoios_ordenados:
            if (
                apoio.tipo == TipoApoio.TERCEIRO_GENERO
                and abs(apoio.posicao - xr) <= 1e-6
            ):
                raise ValueError(
                    f"Rótula não pode coincidir com engaste em x = {xr:.3f} m."
                )

    for cp in lista_pontuais:
        if cp.posicao < -tol_pos or cp.posicao > comprimento + tol_pos:
            raise ValueError(
                f"Carga pontual fora da viga [0, {comprimento}]: x = {cp.posicao:.3f} m."
            )

    for mc in lista_momentos:
        if mc.posicao < -tol_pos or mc.posicao > comprimento + tol_pos:
            raise ValueError(
                f"Momento concentrado fora da viga [0, {comprimento}]: x = {mc.posicao:.3f} m."
            )
        for xr in lista_rotulas:
            if abs(mc.posicao - xr) <= 1e-6:
                raise ValueError(
                    f"Momento concentrado não pode ser aplicado exatamente sobre uma rótula (x = {xr:.3f} m)."
                )

    for cd in lista_dist:
        if (
            cd.x_inicio < -tol_pos
            or cd.x_fim > comprimento + tol_pos
            or cd.x_fim <= cd.x_inicio + 1e-9
        ):
            raise ValueError(
                f"Trecho inválido [{cd.x_inicio:.3f}, {cd.x_fim:.3f}] para carga distribuída."
            )

    # 1. Construção da malha garantindo nós exatos em todas as singularidades
    pontos_notaveis: list[float] = [0.0, float(comprimento)]
    pontos_notaveis.extend(min(max(a.posicao, 0.0), comprimento) for a in apoios_ordenados)
    pontos_notaveis.extend(lista_rotulas)
    pontos_notaveis.extend(min(max(cp.posicao, 0.0), comprimento) for cp in lista_pontuais)
    pontos_notaveis.extend(min(max(mc.posicao, 0.0), comprimento) for mc in lista_momentos)
    for cd in lista_dist:
        pontos_notaveis.append(min(max(cd.x_inicio, 0.0), comprimento))
        pontos_notaveis.append(min(max(cd.x_fim, 0.0), comprimento))

    marco_coords = _deduplicar_coordenadas(pontos_notaveis)
    h_max = float(comprimento) / float(max(min_elementos, 1))
    nos_lista: list[float] = [marco_coords[0]]
    for i in range(len(marco_coords) - 1):
        xa, xb = marco_coords[i], marco_coords[i + 1]
        n_sub = max(1, int(math.ceil((xb - xa) / h_max)))
        for s in range(1, n_sub + 1):
            nos_lista.append(xa + (xb - xa) * (s / n_sub))

    nos = np.array(nos_lista, dtype=float)
    n_nos = nos.shape[0]
    n_elems = n_nos - 1

    # 2. Mapeamento de graus de liberdade (desacoplando rotação em rótulas Gerber)
    indices_rotulas = {_localizar_indice_no(nos, xr) for xr in _deduplicar_coordenadas(lista_rotulas)}
    dof_v: list[int] = []
    dof_theta_esq: list[int] = []
    dof_theta_dir: list[int] = []
    contador_dof = 0

    for k in range(n_nos):
        dof_v.append(contador_dof)
        contador_dof += 1
        if k in indices_rotulas:
            dof_theta_esq.append(contador_dof)
            dof_theta_dir.append(contador_dof + 1)
            contador_dof += 2
        else:
            dof_theta_esq.append(contador_dof)
            dof_theta_dir.append(contador_dof)
            contador_dof += 1

    n_dofs = contador_dof
    K_norm = np.zeros((n_dofs, n_dofs), dtype=float)
    F = np.zeros(n_dofs, dtype=float)

    # 3. Montagem global de K_norm (com EI = 1 para melhor condicionamento) e F
    s_gauss_grid = np.linspace(0.0, 1.0, 21)
    k_elems: list[np.ndarray] = []
    f_eq_elems: list[np.ndarray] = []
    dofs_elems: list[list[int]] = []

    for e in range(n_elems):
        xa = float(nos[e])
        xb = float(nos[e + 1])
        le = xb - xa

        ke = _matriz_rigidez_euler_bernoulli_unitaria(le)
        s_loc = s_gauss_grid * le
        q_loc = _carga_distribuida_no_elemento(s_loc, xa, lista_dist)
        n1, n2, n3, n4 = _funcoes_forma_hermite(s_gauss_grid, le)

        feq = np.array(
            [
                float(_integrar(s_loc, -q_loc * n1, metodo_integracao, acumulado=False)),
                float(_integrar(s_loc, -q_loc * n2, metodo_integracao, acumulado=False)),
                float(_integrar(s_loc, -q_loc * n3, metodo_integracao, acumulado=False)),
                float(_integrar(s_loc, -q_loc * n4, metodo_integracao, acumulado=False)),
            ],
            dtype=float,
        )

        dofs = [dof_v[e], dof_theta_dir[e], dof_v[e + 1], dof_theta_esq[e + 1]]
        for r in range(4):
            F[dofs[r]] += feq[r]
            for c in range(4):
                K_norm[dofs[r], dofs[c]] += ke[r, c]

        k_elems.append(ke)
        f_eq_elems.append(feq)
        dofs_elems.append(dofs)

    for cp in lista_pontuais:
        idx_no = _localizar_indice_no(nos, min(max(cp.posicao, 0.0), comprimento))
        F[dof_v[idx_no]] -= float(cp.valor)

    for mc in lista_momentos:
        idx_no = _localizar_indice_no(nos, min(max(mc.posicao, 0.0), comprimento))
        F[dof_theta_dir[idx_no]] += float(mc.valor)

    # 4. Condições de contorno e detecção de instabilidade via eliminação de Gauss
    K_orig = K_norm.copy()
    F_orig = F.copy()

    dofs_restritos_set: set[int] = set()
    apoios_no: list[tuple[Apoio, int]] = []
    for apoio in apoios_ordenados:
        idx_no = _localizar_indice_no(nos, min(max(apoio.posicao, 0.0), comprimento))
        apoios_no.append((apoio, idx_no))
        dofs_restritos_set.add(dof_v[idx_no])
        if apoio.tipo == TipoApoio.TERCEIRO_GENERO:
            dofs_restritos_set.add(dof_theta_esq[idx_no])
            dofs_restritos_set.add(dof_theta_dir[idx_no])

    dofs_livres = [d for d in range(n_dofs) if d not in dofs_restritos_set]
    if not dofs_livres:
        raise ValueError("Todos os graus de liberdade estão restringidos.")

    K_ff = K_norm[np.ix_(dofs_livres, dofs_livres)]
    F_f = F[dofs_livres]
    tol_estab = 1e-9 / max(1.0, (float(comprimento) / float(max(min_elementos, 1))) ** 3)

    try:
        z_f = eliminacao_gauss(K_ff, F_f, tol=tol_estab)
    except ValueError as exc:
        raise ValueError(
            "Estrutura instável (hipostática ou mecanismo): verifique a quantidade, "
            "a posição dos apoios e as rótulas internas."
        ) from exc

    z = np.zeros(n_dofs, dtype=float)
    for pos_f, dof_global in enumerate(dofs_livres):
        z[dof_global] = z_f[pos_f]

    # 5. Reações de apoio exatas a partir do equilíbrio nodal global
    reacoes_nodais = K_orig @ z - F_orig
    reacoes_apoios: list[ReacaoApoio] = []
    for apoio, idx_no in apoios_no:
        r_y = float(reacoes_nodais[dof_v[idx_no]])
        m_reacao = 0.0
        if apoio.tipo == TipoApoio.TERCEIRO_GENERO:
            r_theta = float(reacoes_nodais[dof_theta_dir[idx_no]])
            m_reacao = (
                r_theta
                if abs(apoio.posicao - comprimento) <= tol_pos
                else -r_theta
            )
        reacoes_apoios.append(
            ReacaoApoio(
                posicao=apoio.posicao,
                tipo=apoio.tipo,
                r_y=r_y,
                m_reacao=m_reacao,
            )
        )

    # 6. Pós-processamento dos diagramas V(x), M(x), y(x) e raízes via bisseção
    n_pts_elem = 9  # 8 subintervalos (par para Simpson)
    xi_local = np.linspace(0.0, 1.0, n_pts_elem)

    x_trechos: list[np.ndarray] = []
    q_trechos: list[np.ndarray] = []
    v_trechos: list[np.ndarray] = []
    m_trechos: list[np.ndarray] = []
    y_trechos: list[np.ndarray] = []
    raizes_cortante: list[tuple[float, int]] = []
    candidatos_momento: list[tuple[float, float]] = []

    for e in range(n_elems):
        xa = float(nos[e])
        xb = float(nos[e + 1])
        le = xb - xa
        s_loc = xi_local * le
        x_loc = xa + s_loc

        dofs = dofs_elems[e]
        z_e = np.array([z[d] for d in dofs], dtype=float)
        f_int = k_elems[e] @ z_e - f_eq_elems[e]

        v_esq = float(f_int[0])
        m_esq = -float(f_int[1])

        q_loc = _carga_distribuida_no_elemento(s_loc, xa, lista_dist)
        q_acum = np.asarray(
            _integrar(s_loc, q_loc, metodo_integracao, acumulado=True), dtype=float
        )
        v_loc = v_esq - q_acum
        v_acum = np.asarray(
            _integrar(s_loc, v_loc, metodo_integracao, acumulado=True), dtype=float
        )
        m_loc = m_esq + v_acum

        n1, n2, n3, n4 = _funcoes_forma_hermite(xi_local, le)
        y_loc = (
            n1 * z_e[0] + n2 * z_e[1] + n3 * z_e[2] + n4 * z_e[3]
        ) / float(rigidez_ei)

        x_trechos.append(x_loc)
        q_trechos.append(q_loc)
        v_trechos.append(v_loc)
        m_trechos.append(m_loc)
        y_trechos.append(y_loc)

        # Candidatos a extremos nos nós do elemento e raízes internas via bisseção
        for i_loc in range(n_pts_elem):
            candidatos_momento.append((float(x_loc[i_loc]), float(m_loc[i_loc])))

        tol_v = 1e-10 * max(1.0, float(np.max(np.abs(v_loc))))
        for i_loc in range(n_pts_elem):
            if abs(v_loc[i_loc]) <= tol_v:
                x_cand = float(x_loc[i_loc])
                if not raizes_cortante or abs(raizes_cortante[-1][0] - x_cand) > 1e-6:
                    raizes_cortante.append((x_cand, 0))

        for i_loc in range(n_pts_elem - 1):
            v0 = float(v_loc[i_loc])
            v1 = float(v_loc[i_loc + 1])
            if v0 * v1 < 0.0 and abs(v0) > tol_v and abs(v1) > tol_v:
                x0 = float(x_loc[i_loc])
                x1 = float(x_loc[i_loc + 1])
                dx = x1 - x0

                def _v_seg(
                    xi: float,
                    xa_seg: float = x0,
                    va_seg: float = v0,
                    vb_seg: float = v1,
                    delta_seg: float = dx,
                ) -> float:
                    return va_seg + (vb_seg - va_seg) * ((xi - xa_seg) / delta_seg)

                x_zero, iters = bissecao(_v_seg, x0, x1, tol=1e-6, max_iter=100)
                v_zero = _v_seg(x_zero)
                m_zero = float(m_loc[i_loc]) + 0.5 * (v0 + v_zero) * (x_zero - x0)
                if not raizes_cortante or abs(raizes_cortante[-1][0] - x_zero) > 1e-6:
                    raizes_cortante.append((x_zero, iters))
                candidatos_momento.append((x_zero, m_zero))

    x_all = np.concatenate(x_trechos)
    q_all = np.concatenate(q_trechos)
    v_all = np.concatenate(v_trechos)
    m_all = np.concatenate(m_trechos)
    y_all = np.concatenate(y_trechos)

    idx_v_max = int(np.argmax(np.abs(v_all)))
    v_max_abs = float(v_all[idx_v_max])
    x_v_max_abs = float(x_all[idx_v_max])

    x_m_abs, m_max_abs = max(candidatos_momento, key=lambda par: abs(par[1]))
    positivos = [par for par in candidatos_momento if par[1] >= 0.0]
    if positivos:
        x_m_pos, m_max_pos = max(positivos, key=lambda par: par[1])
    else:
        x_m_pos, m_max_pos = float(x_all[0]), 0.0

    idx_y_max = int(np.argmax(np.abs(y_all)))
    flecha_max = float(abs(y_all[idx_y_max]))
    x_flecha_max = float(x_all[idx_y_max])

    return ResultadoVigaGeral(
        x=x_all,
        carga=q_all,
        cortante=v_all,
        momento=m_all,
        deflexao=y_all,
        reacoes_apoios=reacoes_apoios,
        cortante_max_abs=v_max_abs,
        x_cortante_max_abs=x_v_max_abs,
        momento_max_abs=float(m_max_abs),
        x_momento_max_abs=float(x_m_abs),
        momento_max_positivo=float(m_max_pos),
        x_momento_max_positivo=float(x_m_pos),
        raizes_cortante=raizes_cortante,
        flecha_max=flecha_max,
        x_flecha_max=x_flecha_max,
        num_elementos=n_elems,
        num_dofs=n_dofs,
        num_dofs_livres=len(dofs_livres),
        metodo_integracao=metodo_integracao,
    )
