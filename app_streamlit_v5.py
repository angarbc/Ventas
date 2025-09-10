# -*- coding: utf-8 -*-
import re
import pandas as pd
import numpy as np
import streamlit as st
from io import BytesIO

def excel_col_to_index(col: str) -> int:
    col = col.strip().upper()
    acc = 0
    for ch in col:
        acc = acc * 26 + (ord(ch) - ord('A') + 1)
    return acc - 1

def pick_col_by_letter(df: pd.DataFrame, col_letter: str) -> str:
    idx = excel_col_to_index(col_letter)
    if idx < 0 or idx >= len(df.columns):
        raise IndexError(f"La columna {col_letter} está fuera de rango. El archivo tiene {len(df.columns)} columnas.")
    return df.columns[idx]

def extract_zona(v):
    if pd.isna(v):
        return np.nan
    s = str(v)
    m = re.match(r"\s*(\d+)", s)
    if m:
        try:
            return float(m.group(1))
        except:
            return np.nan
    return np.nan

def ensure_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0)

def format_percent_for_display(series: pd.Series) -> pd.Series:
    def fmt(x):
        try:
            if pd.isna(x):
                return "0%"
            if abs(x - 1.0) < 1e-9:
                return "100%"
            return f"{round(x*100, 1)}%"
        except Exception:
            return "0%"
    return series.apply(fmt)

def add_kpis_and_order(df: pd.DataFrame,
                       req_col="Piezas Requeridas", vend_col="Piezas Vendidas",
                       proj_col="Proyección", inv_col="Inventario", prom_sem_col="Promedio Semanal",
                       drop_cols=("Zona",), avance_name="Avance"):
    req = df[req_col].replace(0, np.nan)
    avance = (df[vend_col] / req).fillna(1.0)  # si req=0 -> 100%
    df[avance_name] = avance
    df[proj_col] = (df[proj_col] / req).fillna(0.0)  # si req=0 -> 0%

    key_cols = [c for c in df.columns
                if c not in {avance_name, req_col, vend_col, proj_col, inv_col, prom_sem_col}
                and c not in set(drop_cols)]
    ordered = key_cols + [avance_name, proj_col, req_col, vend_col]
    if inv_col in df.columns:
        ordered += [inv_col]
    if prom_sem_col in df.columns:
        ordered += [prom_sem_col]
    df = df[[c for c in ordered if c in df.columns]]
    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    return df

def build_tables(df: pd.DataFrame, **kwargs):
    supervisor_col_letter=kwargs.get("supervisor_col_letter","A")
    promotor_col_letter=kwargs.get("promotor_col_letter","B")
    cadena_col_letter=kwargs.get("cadena_col_letter","C")
    formato_col_letter=kwargs.get("formato_col_letter","D")
    sucursal_col_letter=kwargs.get("sucursal_col_letter","F")
    categoria_col_letter=kwargs.get("categoria_col_letter","G")
    articulo_col_letter=kwargs.get("articulo_col_letter","I")
    req_col_letter=kwargs.get("req_col_letter","AC")
    vend_col_letter=kwargs.get("vend_col_letter","AD")
    proj_col_letter=kwargs.get("proj_col_letter","AG")
    prom_sem_col_letter=kwargs.get("prom_sem_col_letter","S")
    inv_col_letter=kwargs.get("inv_col_letter","P")
    zonas_validas=kwargs.get("zonas_validas",(1,2,3,4,5,6))

    c_sup = pick_col_by_letter(df, supervisor_col_letter)
    c_pro = pick_col_by_letter(df, promotor_col_letter)
    c_cad = pick_col_by_letter(df, cadena_col_letter)
    c_for = pick_col_by_letter(df, formato_col_letter)
    c_suc = pick_col_by_letter(df, sucursal_col_letter)
    c_cat = pick_col_by_letter(df, categoria_col_letter)
    c_art = pick_col_by_letter(df, articulo_col_letter)
    c_req = pick_col_by_letter(df, req_col_letter)
    c_vend = pick_col_by_letter(df, vend_col_letter)
    c_proj = pick_col_by_letter(df, proj_col_letter)
    c_ps   = pick_col_by_letter(df, prom_sem_col_letter)
    c_inv  = pick_col_by_letter(df, inv_col_letter)

    df = df.copy()
    df["_ZONA_"] = df[c_sup].apply(extract_zona)
    df = df[df["_ZONA_"].isin(zonas_validas)]

    df["_REQ_"]    = ensure_numeric(df[c_req])
    df["_VEND_"]   = ensure_numeric(df[c_vend])
    df["_PROJ_"]   = ensure_numeric(df[c_proj])
    df["_PSEMAN_"] = ensure_numeric(df[c_ps])
    df["_INV_"]    = ensure_numeric(df[c_inv])

    por_sucursal = (
        df.groupby([c_sup, c_pro, c_for, c_suc], dropna=False)[["_REQ_", "_VEND_", "_PROJ_", "_INV_", "_PSEMAN_"]]
          .sum(min_count=1)
          .reset_index()
          .rename(columns={c_sup:"Supervisor", c_pro:"Promotor", c_for:"Formato", c_suc:"Sucursal",
                           "_REQ_":"Piezas Requeridas", "_VEND_":"Piezas Vendidas", "_PROJ_":"Proyección",
                           "_INV_":"Inventario", "_PSEMAN_":"Promedio Semanal"})
    )
    por_sucursal = add_kpis_and_order(por_sucursal)

    por_promotor = (
        df.groupby([c_sup, c_pro], dropna=False)[["_REQ_", "_VEND_", "_PROJ_", "_INV_", "_PSEMAN_"]]
          .sum(min_count=1)
          .reset_index()
          .rename(columns={c_sup:"Supervisor", c_pro:"Promotor",
                           "_REQ_":"Piezas Requeridas", "_VEND_":"Piezas Vendidas", "_PROJ_":"Proyección",
                           "_INV_":"Inventario", "_PSEMAN_":"Promedio Semanal"})
    )
    por_promotor = add_kpis_and_order(por_promotor)

    por_supervisor = (
        df.groupby([c_sup], dropna=False)[["_REQ_", "_VEND_", "_PROJ_", "_INV_", "_PSEMAN_"]]
          .sum(min_count=1)
          .reset_index()
          .rename(columns={c_sup:"Supervisor",
                           "_REQ_":"Piezas Requeridas", "_VEND_":"Piezas Vendidas", "_PROJ_":"Proyección",
                           "_INV_":"Inventario", "_PSEMAN_":"Promedio Semanal"})
    )
    por_supervisor = add_kpis_and_order(por_supervisor)

    por_formato = (
        df.groupby([c_sup, c_pro, c_cad, c_for], dropna=False)[["_REQ_", "_VEND_", "_PROJ_", "_INV_", "_PSEMAN_"]]
          .sum(min_count=1)
          .reset_index()
          .rename(columns={c_sup:"Supervisor", c_pro:"Promotor", c_cad:"Cadena", c_for:"Formato",
                           "_REQ_":"Piezas Requeridas", "_VEND_":"Piezas Vendidas", "_PROJ_":"Proyección",
                           "_INV_":"Inventario", "_PSEMAN_":"Promedio Semanal"})
    )
    por_formato = add_kpis_and_order(por_formato)

    por_categoria = (
        df.groupby([c_sup, c_pro, c_cat], dropna=False)[["_REQ_", "_VEND_", "_PROJ_", "_INV_", "_PSEMAN_"]]
          .sum(min_count=1)
          .reset_index()
          .rename(columns={c_sup:"Supervisor", c_pro:"Promotor", c_cat:"Categoría",
                           "_REQ_":"Piezas Requeridas", "_VEND_":"Piezas Vendidas", "_PROJ_":"Proyección",
                           "_INV_":"Inventario", "_PSEMAN_":"Promedio Semanal"})
    )
    por_categoria = add_kpis_and_order(por_categoria)

    return {
        "Por Sucursal": por_sucursal,
        "Por Promotor": por_promotor,
        "Por Supervisor": por_supervisor,
        "Por Formato": por_formato,
        "Por Categoría": por_categoria,
    }

def to_excel_bytes(tabs: dict) -> bytes:
    bio = BytesIO()
    import xlsxwriter
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        wb = writer.book
        pct = wb.add_format({'num_format': '[=1]0%;0.0%'})
        for sheet_name, dfi in tabs.items():
            dfi.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            for i, col in enumerate(dfi.columns):
                max_len = max([len(str(col))] + [len(str(x)) for x in dfi[col].astype(str).values.tolist()])
                ws.set_column(i, i, min(max_len + 2, 60))
                if col in ("Avance", "Proyección"):
                    ws.set_column(i, i, None, pct)
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, max(len(dfi), 1), max(len(dfi.columns)-1, 0))
    bio.seek(0)
    return bio.getvalue()

def single_sheet_excel_bytes(df: pd.DataFrame, sheet_name="Datos") -> bytes:
    bio = BytesIO()
    import xlsxwriter
    with pd.ExcelWriter(bio, engine="xlsxwriter") as writer:
        wb = writer.book
        pct = wb.add_format({'num_format': '[=1]0%;0.0%'})
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        ws = writer.sheets[sheet_name]
        for i, col in enumerate(df.columns):
            max_len = max([len(str(col))] + [len(str(x)) for x in df[col].astype(str).values.tolist()])
            ws.set_column(i, i, min(max_len + 2, 60))
            if col in ("Avance", "Proyección"):
                ws.set_column(i, i, None, pct)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, max(len(df), 1), max(len(df.columns)-1, 0))
    bio.seek(0)
    return bio.getvalue()

st.set_page_config(page_title="Resumen de ventas", page_icon="📊", layout="wide")
st.title("Resumen de ventas")

uploaded = st.file_uploader("Carga tu archivo Excel de ventas", type=["xlsx", "xls"])
with st.expander("⚙️ Configuración de columnas (si tu archivo difiere)"):
    supervisor = st.text_input("Columna Supervisor", value="A")
    promotor   = st.text_input("Columna Promotor", value="B")
    cadena     = st.text_input("Columna Cadena", value="C")
    formato    = st.text_input("Columna Formato", value="D")
    sucursal   = st.text_input("Columna Sucursal", value="F")
    categoria  = st.text_input("Columna Categoría", value="G")
    articulo   = st.text_input("Columna Artículo", value="I")
    req        = st.text_input("Columna Piezas Requeridas", value="AC")
    vend       = st.text_input("Columna Piezas Vendidas", value="AD")
    proj       = st.text_input("Columna Proyección", value="AG")
    prom_sem   = st.text_input("Columna Promedio Semanal", value="S")
    inv        = st.text_input("Columna Inventario", value="P")
    zonas_str  = st.text_input("Zonas válidas (separadas por coma)", value="1,2,3,4,5,6")

if uploaded:
    progress = st.progress(0, text="Leyendo archivo...")
    df = pd.read_excel(uploaded)
    progress.progress(20, text="Preparando y validando columnas...")

    zonas_validas = tuple(int(x.strip()) for x in zonas_str.split(",") if x.strip())
    progress.progress(40, text="Filtrando zonas y normalizando datos...")

    tabs = build_tables(
        df,
        supervisor_col_letter=supervisor,
        promotor_col_letter=promotor,
        cadena_col_letter=cadena,
        formato_col_letter=formato,
        sucursal_col_letter=sucursal,
        categoria_col_letter=categoria,
        articulo_col_letter=articulo,
        req_col_letter=req,
        vend_col_letter=vend,
        proj_col_letter=proj,
        prom_sem_col_letter=prom_sem,
        inv_col_letter=inv,
        zonas_validas=zonas_validas,
    )
    progress.progress(70, text="Calculando KPIs y generando vistas...")

    st.success("Datos procesados. Vista previa:")
    max_rows = st.slider("Máximo de filas a mostrar por tabla (vista previa)", min_value=50, max_value=5000, value=1000, step=50)
    for k, dfi in tabs.items():
        st.subheader(k)
        view_df = dfi.copy()
        if "Avance" in view_df.columns:
            view_df["Avance"] = format_percent_for_display(view_df["Avance"])
        if "Proyección" in view_df.columns:
            view_df["Proyección"] = format_percent_for_display(view_df["Proyección"])
        st.dataframe(view_df.head(max_rows), hide_index=True, use_container_width=True)

    progress.progress(85, text="Preparando archivos de descarga...")
    for k, dfi in tabs.items():
        one_bytes = single_sheet_excel_bytes(dfi, sheet_name=k)
        st.download_button(f"⬇️ Descargar esta tabla ({k})",
                           data=one_bytes,
                           file_name=f"Resumen de ventas - {k}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    xls_bytes = to_excel_bytes(tabs)
    st.download_button("📘⬇️ Descargar libro con todas las tablas",
                       data=xls_bytes,
                       file_name="Resumen de ventas.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    progress.progress(100, text="Listo ✅")
