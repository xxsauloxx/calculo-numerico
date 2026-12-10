"""Ponto de entrada fullscreen da Calculadora Numérica de Vigas estilo Ftool.

Renderiza exclusivamente o componente CAD bidirecional ``cad_canvas`` em 100%
da janela, executando toda a modelagem estrutural (MEF 1D), integração numérica,
localização de raízes (Bisseção) e estudo de convergência no núcleo Python.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.viga_solver import (
    Apoio,
    CargaDistribuida,
    CargaPontual,
    MomentoConcentrado,
    ResultadoVigaGeral,
    TipoApoio,
    carga_uniforme,
    resolver_viga,
    resolver_viga_geral,
    solucao_analitica_uniforme,
)

st.set_page_config(
    page_title="VIGA CAD — Calculadora Numérica de Vigas",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_CAD_COMPONENT_DIR = Path(__file__).resolve().parent / "components" / "cad_canvas"
cad_canvas = components.declare_component("cad_canvas", path=str(_CAD_COMPONENT_DIR))


def _injetar_estilo_fullscreen(modo_escuro: bool) -> None:
    """Remove elementos padrão do Streamlit para uso em tela cheia total."""
    bg = "#111316" if modo_escuro else "#F6F8FA"
    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"],
        header[data-testid="stHeader"],
        [data-testid="stToolbar"],
        footer {{
            display: none !important;
        }}

        html, body, .stApp {{
            background-color: {bg} !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow-x: hidden !important;
        }}

        .stMainBlockContainer,
        [data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 100% !important;
            width: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
        }}

        [data-testid="stVerticalBlock"],
        [data-testid="stElementContainer"] {{
            gap: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        iframe {{
            width: 100% !important;
            display: block !important;
            border: none !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _inicializar_estado() -> None:
    """Inicializa o estado da sessão com uma Viga Gerber padrão."""
    if "cad_inicializado" not in st.session_state:
        st.session_state["cad_inicializado"] = True
        st.session_state["cad_rev"] = 0
        st.session_state["modo_escuro"] = True
        st.session_state["metodo_integracao"] = "simpson"
        st.session_state["n_subintervalos"] = 200
        st.session_state["caso_bench"] = "biapoiada"
        st.session_state["comprimento"] = 10.0
        st.session_state["rigidez_ei"] = 15000.0
        st.session_state["apoios"] = [
            {"posicao": 0.0, "tipo": "2_genero"},
            {"posicao": 6.0, "tipo": "1_genero"},
            {"posicao": 10.0, "tipo": "1_genero"},
        ]
        st.session_state["rotulas"] = [8.0]
        st.session_state["cargas_pontuais"] = []
        st.session_state["cargas_distribuidas"] = [
            {"x_inicio": 0.0, "x_fim": 10.0, "q_inicio": 10.0, "q_fim": 10.0}
        ]
        st.session_state["momentos_concentrados"] = []


def _estado_para_cad() -> dict[str, object]:
    """Serializa o estado atual da sessão para envio ao componente ``cad_canvas``."""
    return {
        "comprimento": float(st.session_state["comprimento"]),
        "rigidez_ei": float(st.session_state["rigidez_ei"]),
        "apoios": list(st.session_state["apoios"]),
        "rotulas": list(st.session_state["rotulas"]),
        "cargas_pontuais": list(st.session_state["cargas_pontuais"]),
        "cargas_distribuidas": list(st.session_state["cargas_distribuidas"]),
        "momentos_concentrados": list(st.session_state["momentos_concentrados"]),
        "modo_escuro": bool(st.session_state["modo_escuro"]),
        "metodo_integracao": str(st.session_state["metodo_integracao"]),
        "n_subintervalos": int(st.session_state["n_subintervalos"]),
        "caso_bench": str(st.session_state["caso_bench"]),
    }


def _sincronizar_retorno_cad(cad_value: object) -> bool:
    """Atualiza ``st.session_state`` quando o componente CAD emite nova revisão."""
    if not isinstance(cad_value, dict):
        return False
    rev = int(cad_value.get("rev", 0))
    if rev <= int(st.session_state.get("cad_rev", 0)):
        return False

    novo_estado = cad_value.get("state")
    if not isinstance(novo_estado, dict):
        return False

    st.session_state["cad_rev"] = rev
    st.session_state["comprimento"] = float(novo_estado.get("comprimento", 10.0))
    st.session_state["rigidez_ei"] = float(novo_estado.get("rigidez_ei", 15000.0))
    st.session_state["apoios"] = list(novo_estado.get("apoios", []))
    st.session_state["rotulas"] = [float(r) for r in novo_estado.get("rotulas", [])]
    st.session_state["cargas_pontuais"] = list(novo_estado.get("cargas_pontuais", []))
    st.session_state["cargas_distribuidas"] = list(novo_estado.get("cargas_distribuidas", []))
    st.session_state["momentos_concentrados"] = list(novo_estado.get("momentos_concentrados", []))
    st.session_state["modo_escuro"] = bool(novo_estado.get("modo_escuro", True))

    metodo = str(novo_estado.get("metodo_integracao", "simpson"))
    st.session_state["metodo_integracao"] = (
        metodo if metodo in {"simpson", "trapezios"} else "simpson"
    )
    n_sub = int(novo_estado.get("n_subintervalos", 200))
    st.session_state["n_subintervalos"] = max(40, min(300, n_sub))

    caso = str(novo_estado.get("caso_bench", "biapoiada"))
    st.session_state["caso_bench"] = (
        caso if caso in {"biapoiada", "balanco", "engastada_apoiada"} else "biapoiada"
    )
    return True


def _payload_diagramas(resultado: ResultadoVigaGeral | None) -> dict[str, object] | None:
    """Converte vetores, extremos e resumo MEF para o componente ``cad_canvas``."""
    if resultado is None:
        return None
    return {
        "x": [round(float(v), 6) for v in resultado.x],
        "V": [round(float(v), 6) for v in resultado.cortante],
        "M": [round(float(v), 6) for v in resultado.momento],
        "y_mm": [round(float(v) * 1000.0, 6) for v in resultado.deflexao],
        "v_max_abs": float(resultado.cortante_max_abs),
        "x_v_max_abs": float(resultado.x_cortante_max_abs),
        "m_max_abs": float(resultado.momento_max_abs),
        "x_m_max_abs": float(resultado.x_momento_max_abs),
        "m_max_pos": float(resultado.momento_max_positivo),
        "x_m_max_pos": float(resultado.x_momento_max_positivo),
        "flecha_max_mm": float(resultado.flecha_max * 1000.0),
        "x_flecha_max": float(resultado.x_flecha_max),
        "raizes_cortante": [[float(xz), int(it)] for xz, it in resultado.raizes_cortante],
        "num_elementos": int(resultado.num_elementos),
        "num_dofs": int(resultado.num_dofs),
        "num_dofs_livres": int(resultado.num_dofs_livres),
    }


@st.cache_data(show_spinner=False)
def _calcular_convergencia(
    comprimento: float,
    rigidez_ei: float,
    n_max_conv: int,
    caso_bench: str,
) -> dict[str, object]:
    """Executa o estudo de convergência Trapézios vs. Simpson contra solução analítica."""
    q_ref = 10.0
    if caso_bench == "biapoiada":
        apoios_bench = [
            Apoio(0.0, TipoApoio.SEGUNDO_GENERO),
            Apoio(comprimento, TipoApoio.PRIMEIRO_GENERO),
        ]
    elif caso_bench == "balanco":
        apoios_bench = [Apoio(0.0, TipoApoio.TERCEIRO_GENERO)]
    else:
        apoios_bench = [
            Apoio(0.0, TipoApoio.TERCEIRO_GENERO),
            Apoio(comprimento, TipoApoio.PRIMEIRO_GENERO),
        ]

    analitico = solucao_analitica_uniforme(caso_bench, comprimento, rigidez_ei, q_ref)
    flecha_ref = analitico["flecha_max"]
    q_fn = carga_uniforme(q_ref)

    n_valores = sorted(
        {10, 20, 40, 80, 120, n_max_conv}
        | {v for v in [160, 200, 240, 280] if v < n_max_conv}
    )

    linhas: list[dict[str, float | int]] = []
    for n_sub in n_valores:
        r_t = resolver_viga(comprimento, rigidez_ei, q_fn, apoios_bench, n_sub + 1, "trapezios")
        r_s = resolver_viga(comprimento, rigidez_ei, q_fn, apoios_bench, n_sub + 1, "simpson")
        err_t = 100.0 * abs(r_t.flecha_max - flecha_ref) / flecha_ref
        err_s = 100.0 * abs(r_s.flecha_max - flecha_ref) / flecha_ref
        linhas.append(
            {
                "n": int(n_sub),
                "trap_mm": float(r_t.flecha_max * 1000.0),
                "err_trap": float(max(err_t, 1e-12)),
                "simp_mm": float(r_s.flecha_max * 1000.0),
                "err_simp": float(max(err_s, 1e-12)),
            }
        )

    return {
        "caso": caso_bench,
        "q_ref": q_ref,
        "flecha_analitica_mm": float(flecha_ref * 1000.0),
        "linhas": linhas,
    }


def main() -> None:
    """Ponto de entrada fullscreen da aplicação."""
    _inicializar_estado()
    _injetar_estilo_fullscreen(bool(st.session_state["modo_escuro"]))

    comprimento = float(st.session_state["comprimento"])
    rigidez_ei = float(st.session_state["rigidez_ei"])
    apoios = [Apoio(float(a["posicao"]), TipoApoio(a["tipo"])) for a in st.session_state["apoios"]]
    rotulas = [float(r) for r in st.session_state["rotulas"]]
    cargas_pontuais = [
        CargaPontual(float(p["posicao"]), float(p["valor"]))
        for p in st.session_state["cargas_pontuais"]
    ]
    cargas_distribuidas = [
        CargaDistribuida(
            float(d["x_inicio"]),
            float(d["x_fim"]),
            float(d["q_inicio"]),
            float(d["q_fim"]),
        )
        for d in st.session_state["cargas_distribuidas"]
    ]
    momentos_concentrados = [
        MomentoConcentrado(float(m["posicao"]), float(m["valor"]))
        for m in st.session_state["momentos_concentrados"]
    ]
    metodo_integ = str(st.session_state["metodo_integracao"])
    n_subintervalos = int(st.session_state["n_subintervalos"])
    caso_bench = str(st.session_state["caso_bench"])

    resultado: ResultadoVigaGeral | None = None
    erro_estrutural: str | None = None
    try:
        resultado = resolver_viga_geral(
            comprimento=comprimento,
            rigidez_ei=rigidez_ei,
            apoios=apoios,
            rotulas=rotulas,
            cargas_pontuais=cargas_pontuais,
            cargas_distribuidas=cargas_distribuidas,
            momentos_concentrados=momentos_concentrados,
            metodo_integracao=metodo_integ,
        )
    except ValueError as exc:
        erro_estrutural = str(exc)

    reacoes_payload = (
        [
            {
                "posicao": r.posicao,
                "tipo": r.tipo.value,
                "r_y": r.r_y,
                "m_reacao": r.m_reacao,
            }
            for r in resultado.reacoes_apoios
        ]
        if resultado is not None
        else []
    )

    convergencia_payload = _calcular_convergencia(
        comprimento=comprimento,
        rigidez_ei=rigidez_ei,
        n_max_conv=n_subintervalos,
        caso_bench=caso_bench,
    )

    cad_value = cad_canvas(
        state=_estado_para_cad(),
        reacoes=reacoes_payload,
        diagramas=_payload_diagramas(resultado),
        convergencia=convergencia_payload,
        erro=erro_estrutural,
        key="cad_viga",
    )
    if _sincronizar_retorno_cad(cad_value):
        st.rerun()


if __name__ == "__main__":
    main()
