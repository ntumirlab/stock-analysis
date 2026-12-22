"""
台股多空轉折模型頁面
====================
上半為 K 線，下方依序為分數、現貨檔數差、選擇權 P/C、技術面四個面板，持有期間以底色從買進日框到賣出日，
買進／賣出訊號日在 K 線上以 ▲／▼ 標示。圖表下方兩張明細表：買賣訊號明細（每日各維度是否成立、訊號與持有狀態）
與分數明細（S4 各條件的數值與計分）。預設顯示最近 2 個月，可切換時間範圍（最長 1 年）。

買賣規則為 docs/20261205_market_regime_and_or_0050.md 的情境二（買 和/或、賣 或/或），門檻固定；
評分與訊號邏輯見 strategy_class/market_regime_model.py（與 0050 進出場策略共用）。
資料與分數於啟動時計算一次並快取於伺服器記憶體（見 alan_dashboard/cache.py），
每次請求只回傳選定期間的圖表與明細。
"""

from datetime import timedelta

import dash
from dash import dcc, html, dash_table, Input, Output, callback
from dash.dash_table.Format import Format, Scheme, Sign, Symbol
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from finlab import data

from alan_dashboard.cache import PageCache, REFRESH_LABEL
from strategy_class.market_regime_model import (
    BREADTH_BUY, BREADTH_SELL, BREADTH_THRESHOLD, PCR_FAR_SHORT, PCR_NEAR_LONG, PCR_NEAR_SHORT, PCR_NEAR_STRONG,
    PCR_TRADE, SCORE_BUY, SCORE_SELL, TOP_N,
    compute_components, listed_common_stocks, ma_direction_breadth, top_n_membership, trade_signals,
    txo_put_call_ratio,
)
from alan_dashboard.theme import COLOR, FONT, CARD_STYLE, kpi_card

dash.register_page(__name__, path='/', name='多空轉折模型', title='台股多空轉折模型', order=0)

# ── Constants ─────────────────────────────────────────────────────────────────

# 台灣慣例：紅 = 漲／買進／持有，綠 = 跌／賣出
_C = {
    'buy':       '#ef5350',
    'sell':      '#26a69a',
    'neutral':   '#c4c8cf',
    'hold_band': 'rgba(239, 83, 80, 0.11)',
    'near':      '#1f2937',   # 當月 P/C 線
    'far':       '#9ca3af',   # 遠月 P/C 線
}

_PERIOD_DAYS = {
    '1M': 30, '2M': 60, '3M': 90,
    '6M': 180, '1Y': 365,
}
_DEFAULT_PERIOD = '2M'

# 市場設定：分數、3 日線、OSC、KD 都以該市場自身的 K 線計算；現貨檔數差與選擇權 P/C 兩個市場共用。
# dmi：DMI 分的高／中／低門檻（指數與 ETF 波動不同，門檻不同）
# breadth：現貨分的成分股來源；None 表示該市場不計現貨分
# options：選擇權分的 P/C 資料來源；None 表示該市場不計選擇權分
_ETF = '0050'
_MARKET_CONFIG = {
    'TAIEX': {'label': 'TAIEX（加權指數）', 'title': 'TAIEX 加權指數',
              'dmi': (35, 21, 18), 'breadth': 'tw_top150', 'options': 'txo'},
    _ETF:    {'label': '0050（元大台灣50）', 'title': '0050 元大台灣50（還原價）',
              'dmi': (41, 26, 21), 'breadth': 'tw_top150', 'options': 'txo'},
}


# ── Data loading & cache ───────────────────────────────────────────────────────

_TAIEX_DATASETS = {
    'open':  'taiex_total_index:開盤指數',
    'high':  'taiex_total_index:最高指數',
    'low':   'taiex_total_index:最低指數',
    'close': 'taiex_total_index:收盤指數',
}


def _load_inputs() -> dict:
    """載入各市場 OHLC（全歷史，指標暖身用）與現貨分所需的個股資料。"""
    taiex = pd.DataFrame({
        col: data.get(name)['TAIEX'] for col, name in _TAIEX_DATASETS.items()
    }).dropna()
    adj_close = data.get('etl:adj_close')  # 均線方向用還原價，避免除權息造成假跌
    # 0050 還原 OHLC（與回測相同的資料來源；一拆四已處理）
    etf = pd.DataFrame({
        'open': data.get('etl:adj_open')[_ETF],
        'high': data.get('etl:adj_high')[_ETF],
        'low': data.get('etl:adj_low')[_ETF],
        'close': adj_close[_ETF],
    }).dropna()
    return {
        'TAIEX': taiex,
        _ETF: etf,
        'adj_close': adj_close,
        'market_value': data.get('etl:market_value'),
        'categories': data.get('security_categories'),
        # 台指選擇權逐契約未沖銷部位（2025-09-25 起），算當月／遠月 P/C；只留 TXO，其他商品不用
        'txo_liquidity': data.get('tw_taifex_option_liquidity').query("symbol == 'TXO'"),
    }


def _tw_top150_breadth(inputs: dict) -> pd.Series:
    """台灣50 + 台灣中型100（以市值前 150、季度審核與緩衝規則模擬）三線同向檔數差（還原價）。

    與其他指標、回測腳本一樣用全歷史算（約 0.4 秒）：成分名單從 2007 年第一次審核才開始，
    之前檔數差為無值，均線暖身期落在名單開始之前，不會產生假的 0。
    """
    universe = listed_common_stocks(inputs['categories'])
    membership = top_n_membership(inputs['market_value'], universe, n=TOP_N)
    return ma_direction_breadth(inputs['adj_close'], membership)


def _build(inputs: dict) -> dict:
    """對每個市場計算各條件分數與買賣訊號；快取內容為 {market: {'ohlc', 'components', 'signals'}}。"""
    breadth = {'tw_top150': _tw_top150_breadth(inputs)}
    options = {'txo': txo_put_call_ratio(inputs['txo_liquidity'])}
    markets = {}
    for market, cfg in _MARKET_CONFIG.items():
        ohlc = inputs[market]
        # P/C 資料起始前或尚未更新的日期為 NaN：計 0 分、明細表顯示「—」
        pcr = options[cfg['options']] if cfg['options'] else None
        components = compute_components(ohlc, *cfg['dmi'], breadth_diff=breadth.get(cfg['breadth']), pcr=pcr)
        markets[market] = {'ohlc': ohlc, 'components': components, 'signals': trade_signals(components)}
    return {'markets': markets}


_page_cache = PageCache('market_regime', _load_inputs, _build)
_page_cache.refresh()  # 啟動時計算一次（失敗即讓 worker 啟動失敗，與先前行為一致）


# ── Formatting helpers ─────────────────────────────────────────────────────────

def _signed(v) -> str:
    v = int(v)
    return f'+{v}' if v > 0 else str(v)


_DIR_SYMBOL = {1: '↑', -1: '↓', 0: '—'}
_COND_TEXT = {1: '買', -1: '賣', 0: '—'}
_TECH_TEXT = {1: '↑', -1: '↓', 0: '—'}
_SIGNAL_TEXT = {1: '🔴 買進', -1: '🟢 賣出', 0: ''}
# 條件成立但狀態沒變（已持有時再買、已空手時再賣）
_SIGNAL_SAME_TEXT = {1: '買進（已持有）', -1: '賣出（已空手）', 0: ''}
_STATE_TEXT = {1.0: '持有', 0.0: '空手'}
_STATE_TRADE_TEXT = {1.0: '持有（今日買進）', 0.0: '空手（今日賣出）'}


def _cond(buy: bool, sell: bool) -> int:
    return 1 if buy else (-1 if sell else 0)


def _arrow(direction: int, score: int) -> str:
    """動能欄：方向箭頭 + 實際計分（小計未達門檻時方向成立但不計分，顯示 0）。"""
    return f'{_DIR_SYMBOL[int(direction)]} {_signed(score)}'


def _kd_cell(k_dir: int, d_dir: int) -> str:
    """KD 欄：K、D 同向（含同時持平）時只顯示一個符號（均線分 ±1 的確認條件）；不同向時分別列出 K、D 方向。"""
    if k_dir == d_dir:
        return _DIR_SYMBOL[int(k_dir)]
    return f'K{_DIR_SYMBOL[int(k_dir)]} D{_DIR_SYMBOL[int(d_dir)]}'


def _kd_tech_cell(k: float, d: float, k_dir: int) -> str:
    """技術面 KD 欄：K 與 D 的相對位置 + K 的方向，如「K>D ↑」；K > D 且 K↑ 為向上、K < D 且 K↓ 為向下。"""
    if pd.isna(k) or pd.isna(d):
        return '—'
    rel = '>' if k > d else ('<' if k < d else '=')
    return f'K{rel}D {_DIR_SYMBOL[int(k_dir)]}'


def _num_or_none(v) -> float | None:
    """轉為 float；缺值回傳 None，交給 Format 的 nully 顯示為「—」。"""
    return None if pd.isna(v) else float(v)


def _int_or_none(v) -> int | None:
    return None if pd.isna(v) else int(v)


def _state_text(row) -> str:
    """狀態欄：當天收盤時的部位；買進／賣出成交當天另外標出。"""
    if row['entry_day'] or row['exit_day']:
        return _STATE_TRADE_TEXT[row['position']]
    return _STATE_TEXT.get(row['position'], '—')


def _signal_of(row) -> int:
    return 1 if row['buy'] else (-1 if row['sell'] else 0)


def _signal_text(row) -> str:
    """訊號欄：進場／出場日為「🔴 買進」「🟢 賣出」；條件成立但狀態沒變的日子標成「買進（已持有）」等灰字。"""
    if row['entry'] or row['exit']:
        return _SIGNAL_TEXT[_signal_of(row)]
    return _SIGNAL_SAME_TEXT[_signal_of(row)]


# ── Tables ─────────────────────────────────────────────────────────────────────

_FMT_SIGNED = Format(sign=Sign.positive, precision=0, scheme=Scheme.fixed, nully='—')
_FMT_INDEX  = Format(group=True, precision=0, scheme=Scheme.fixed)
_FMT_PRICE  = Format(group=True, precision=2, scheme=Scheme.fixed)
_FMT_PCT    = Format(precision=1, scheme=Scheme.fixed, nully='—').symbol(Symbol.yes).symbol_suffix('%')
_FMT_DI     = Format(precision=1, scheme=Scheme.fixed, nully='—')

_TABLE_STYLE = dict(
    sort_action='native',
    page_size=20,
    style_table={'overflowX': 'auto'},
    style_cell={
        'fontFamily': FONT, 'fontSize': '13px', 'padding': '6px 10px',
        'textAlign': 'center', 'color': COLOR['text_secondary'], 'whiteSpace': 'nowrap',
    },
    style_header={
        'fontWeight': '600', 'backgroundColor': '#f9fafb',
        'color': COLOR['text_heading'],
        'borderBottom': f"1px solid {COLOR['border']}",
    },
    style_data={'borderBottom': f"1px solid {COLOR['border']}"},
)


def _close_format(market: str) -> Format:
    return _FMT_INDEX if market == 'TAIEX' else _FMT_PRICE


# 買賣訊號明細：(欄位 id, 顯示名稱, 型別)
_SIGNAL_COLUMNS = [
    ('date', '日期', 'text'), ('close', '收盤', 'numeric'),
    ('total', '總分', 'numeric'), ('score_cond', '分數', 'text'),
    ('breadth_diff', '檔數差', 'numeric'), ('breadth_cond', '現貨', 'text'),
    ('pcr_near', '當月P/C', 'numeric'), ('pcr_far', '遠月P/C', 'numeric'), ('options_cond', '選擇權', 'text'),
    ('ma3', '3日線', 'text'), ('osc', 'OSC', 'text'), ('kd', 'KD', 'text'), ('tech', '技術面', 'text'),
    ('signal', '訊號', 'text'), ('state', '狀態', 'text'),
]
_COND_COLUMNS = ['score_cond', 'breadth_cond', 'options_cond']


def _signal_rows(comp: pd.DataFrame, sig: pd.DataFrame) -> list[dict]:
    rows = []
    for d in comp.index[::-1]:
        r, s = comp.loc[d], sig.loc[d]
        rows.append({
            'date': d.strftime('%Y-%m-%d'),
            'close': float(r['close']),
            'total': int(r['total']),
            'score_cond': _COND_TEXT[_cond(s['score_buy'], s['score_sell'])],
            'breadth_diff': _int_or_none(r['breadth_diff']),
            'breadth_cond': _COND_TEXT[_cond(s['breadth_buy'], s['breadth_sell'])],
            'pcr_near': _num_or_none(r['pcr_near']),
            'pcr_far': _num_or_none(r['pcr_far']),
            'options_cond': _COND_TEXT[_cond(s['options_buy'], s['options_sell'])],
            'ma3': _DIR_SYMBOL[int(r['ma3_dir'])],
            'osc': _DIR_SYMBOL[int(r['osc_dir'])],
            'kd': _kd_tech_cell(r['k'], r['d'], r['k_dir']),
            'tech': _TECH_TEXT[int(s['tech'])],
            'signal': _signal_text(s),
            'state': _state_text(s),
        })
    return rows


def _signal_table(comp: pd.DataFrame, sig: pd.DataFrame, market: str) -> dash_table.DataTable:
    buy_style = {'color': _C['buy'], 'fontWeight': '600'}
    sell_style = {'color': _C['sell'], 'fontWeight': '600'}
    colored = [
        {'if': {'filter_query': '{total} > 0', 'column_id': 'total'}, **buy_style},
        {'if': {'filter_query': '{total} < 0', 'column_id': 'total'}, **sell_style},
        {'if': {'filter_query': '{breadth_diff} > 0', 'column_id': 'breadth_diff'}, **buy_style},
        {'if': {'filter_query': '{breadth_diff} < 0', 'column_id': 'breadth_diff'}, **sell_style},
    ]
    for col in _COND_COLUMNS:
        colored += [
            {'if': {'filter_query': f'{{{col}}} = "買"', 'column_id': col}, **buy_style},
            {'if': {'filter_query': f'{{{col}}} = "賣"', 'column_id': col}, **sell_style},
        ]
    for col in ('ma3', 'osc'):
        colored += [
            {'if': {'filter_query': f'{{{col}}} = "↑"', 'column_id': col}, **buy_style},
            {'if': {'filter_query': f'{{{col}}} = "↓"', 'column_id': col}, **sell_style},
        ]
    colored += [
        {'if': {'filter_query': '{kd} = "K>D ↑"', 'column_id': 'kd'}, **buy_style},
        {'if': {'filter_query': '{kd} = "K<D ↓"', 'column_id': 'kd'}, **sell_style},
        {'if': {'filter_query': '{tech} contains "↑"', 'column_id': 'tech'}, **buy_style},
        {'if': {'filter_query': '{tech} contains "↓"', 'column_id': 'tech'}, **sell_style},
        {'if': {'filter_query': '{signal} contains "🔴"', 'column_id': 'signal'}, **buy_style},
        {'if': {'filter_query': '{signal} contains "🟢"', 'column_id': 'signal'}, **sell_style},
        {'if': {'filter_query': '{signal} contains "已"', 'column_id': 'signal'},
         'color': COLOR['text_muted'], 'fontSize': '11px'},
        {'if': {'filter_query': '{state} contains "持有"', 'column_id': 'state'},
         'backgroundColor': _C['hold_band'], **buy_style},
        {'if': {'filter_query': '{state} contains "賣出"', 'column_id': 'state'}, **sell_style},
    ]
    columns = []
    for cid, name, ctype in _SIGNAL_COLUMNS:
        col = {'name': name, 'id': cid, 'type': ctype}
        if cid in ('total', 'breadth_diff'):
            col['format'] = _FMT_SIGNED
        elif cid == 'close':
            col['format'] = _close_format(market)
        elif cid in ('pcr_near', 'pcr_far'):
            col['format'] = _FMT_PCT
        columns.append(col)
    return dash_table.DataTable(data=_signal_rows(comp, sig), columns=columns,
                                style_data_conditional=colored, **_TABLE_STYLE)


# 分數明細：(欄位 id, 顯示名稱, 型別)：numeric 欄以數值排序、由 Format 負責顯示；text 欄為字串
_DETAIL_COLUMNS = [
    ('date', '日期', 'text'), ('close', '收盤', 'numeric'),
    ('ma_above', '站上均線', 'text'), ('kd', 'KD', 'text'), ('ma_score', '均線分', 'numeric'),
    ('plus_di', '+DI', 'numeric'), ('minus_di', '−DI', 'numeric'),
    ('di_score', 'DMI分', 'numeric'),
    ('subtotal', '小計', 'numeric'),
    ('dif', 'DIF', 'text'), ('macd', 'MACD', 'text'),
    ('breadth_diff', '現貨檔數差', 'numeric'), ('breadth_score', '現貨分', 'numeric'),
    ('pcr_near', '當月P/C', 'numeric'), ('pcr_far', '遠月P/C', 'numeric'), ('options_score', '選擇權分', 'numeric'),
    ('total', '總分', 'numeric'),
]
_PCT_COLUMNS = ['pcr_near', 'pcr_far']
_DI_COLUMNS = ['plus_di', 'minus_di']
_SIGNED_NUMERIC = ['ma_score', 'di_score', 'subtotal', 'breadth_diff', 'breadth_score', 'options_score', 'total']
_ARROW_COLUMNS = ['dif', 'macd']  # 內容如「↑ +1」「↓ -1」「↑ 0」，依 +/- 著色


def _detail_rows(comp: pd.DataFrame) -> list[dict]:
    """分數明細表資料（最新日在前）；數值欄保留數值，顯示格式交給 DataTable 的 Format。"""
    rows = []
    for d, r in comp[::-1].iterrows():
        above = [str(w) for w, col in ((5, 'above_ma5'), (10, 'above_ma10'), (20, 'above_ma20')) if r[col]]
        rows.append({
            'date': d.strftime('%Y-%m-%d'),
            'close': float(r['close']),
            'ma_above': '·'.join(above) if above else '—',
            'kd': _kd_cell(r['k_dir'], r['d_dir']),
            'ma_score': int(r['ma_score']),
            'plus_di': _num_or_none(r['plus_di']),
            'minus_di': _num_or_none(r['minus_di']),
            'di_score': int(r['di_score']),
            'subtotal': int(r['subtotal']),
            'dif': _arrow(r['dif_dir'], r['dif_score']),
            'macd': _arrow(r['macd_dir'], r['macd_score']),
            'breadth_diff': _int_or_none(r['breadth_diff']),
            'breadth_score': int(r['breadth_score']),
            'pcr_near': _num_or_none(r['pcr_near']),
            'pcr_far': _num_or_none(r['pcr_far']),
            'options_score': int(r['options_score']),
            'total': int(r['total']),
        })
    return rows


def _detail_table(comp: pd.DataFrame, market: str) -> dash_table.DataTable:
    colored = []
    for col in _SIGNED_NUMERIC:
        colored += [
            {'if': {'filter_query': f'{{{col}}} > 0', 'column_id': col},
             'color': _C['buy'], 'fontWeight': '600'},
            {'if': {'filter_query': f'{{{col}}} < 0', 'column_id': col},
             'color': _C['sell'], 'fontWeight': '600'},
        ]
    for col in _ARROW_COLUMNS:
        colored += [
            {'if': {'filter_query': f'{{{col}}} contains "+"', 'column_id': col},
             'color': _C['buy'], 'fontWeight': '600'},
            {'if': {'filter_query': f'{{{col}}} contains "-"', 'column_id': col},
             'color': _C['sell'], 'fontWeight': '600'},
        ]
    # KD 欄：K、D 同步上升／下降時著色，不同向（K↑ D↓）維持灰字
    colored += [
        {'if': {'filter_query': '{kd} = "↑"', 'column_id': 'kd'},
         'color': _C['buy'], 'fontWeight': '600'},
        {'if': {'filter_query': '{kd} = "↓"', 'column_id': 'kd'},
         'color': _C['sell'], 'fontWeight': '600'},
        {'if': {'column_id': 'total'}, 'backgroundColor': '#f9fafb'},
    ]
    columns = []
    for cid, name, ctype in _DETAIL_COLUMNS:
        col = {'name': name, 'id': cid, 'type': ctype}
        if cid in _SIGNED_NUMERIC:
            col['format'] = _FMT_SIGNED
        elif cid == 'close':
            col['format'] = _close_format(market)
        elif cid in _PCT_COLUMNS:
            col['format'] = _FMT_PCT
        elif cid in _DI_COLUMNS:
            col['format'] = _FMT_DI
        columns.append(col)
    return dash_table.DataTable(data=_detail_rows(comp), columns=columns,
                                style_data_conditional=colored, **_TABLE_STYLE)


# ── Chart ──────────────────────────────────────────────────────────────────────

_ROW_HEIGHTS = [0.40, 0.16, 0.14, 0.16, 0.14]
_PANEL_TITLES = (
    '{title}（▲ 買進訊號日、▼ 賣出訊號日，次一交易日成交；底色 = 持有期間，從買進成交日到賣出成交日）',
    f'分數（買 > {_signed(SCORE_BUY)}、賣 < {_signed(SCORE_SELL)}）',
    f'現貨檔數差（買 > {_signed(BREADTH_BUY)}、賣 < {_signed(BREADTH_SELL)}）',
    f'選擇權未平倉 P/C（買：當月 > {PCR_TRADE}% 且 當月 > 遠月、賣：當月 < {PCR_TRADE}%）',
    '技術面（買進要三項同時 ↑、賣出要三項同時 ↓）',
)
_TECH_ROWS = (('kd_dir_tech', 'KD'), ('osc_dir', 'OSC'), ('ma3_dir', '3 日線'))  # heatmap 由下往上
_TECH_COLORSCALE = [
    [0.0, _C['sell']], [1 / 3, _C['sell']],
    [1 / 3, '#e5e7eb'], [2 / 3, '#e5e7eb'],
    [2 / 3, _C['buy']], [1.0, _C['buy']],
]
_TECH_HOVER = {
    'ma3_dir': {1: '3 日線 ↑', -1: '3 日線 ↓', 0: '3 日線 持平'},
    'osc_dir': {1: 'OSC ↑', -1: 'OSC ↓', 0: 'OSC 持平'},
    'kd_dir_tech': {1: 'K>D 且 K↑', -1: 'K<D 且 K↓', 0: 'KD 未同向'},
}


def _threshold_lines(fig: go.Figure, row: int, *lines) -> None:
    """在指定面板畫門檻參考線；lines 為 (y, 線型, 標籤, 標籤位置)。"""
    for y_val, style, label, pos in lines:
        fig.add_hline(y=y_val, row=row, col=1, line_dash=style, line_color=COLOR['grid_zero'], line_width=1,
                      annotation_text=label, annotation_position=pos,
                      annotation_font_size=10, annotation_font_color=COLOR['text_muted'])


def _holding_runs(sig: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """期間內有部位的連續區段 [(買進成交日, 賣出成交日), ...]（期間開始前已持有者從期間第一天起算）。"""
    held = (sig['position'] == 1.0) | sig['exit_day']  # 賣出當天仍持有到成交，底色框到那天
    runs, start = [], None
    for d, h in held.items():
        if h and start is None:
            start = d
        elif not h and start is not None:
            runs.append((start, prev))
            start = None
        prev = d
    if start is not None:
        runs.append((start, sig.index[-1]))
    return runs


def _tri_color(buy: pd.Series, sell: pd.Series) -> list[str]:
    return [_C['buy'] if b else (_C['sell'] if s else _C['neutral']) for b, s in zip(buy, sell)]


def _figure(ohlc_df: pd.DataFrame, comp: pd.DataFrame, sig: pd.DataFrame, title: str) -> go.Figure:
    dates = ohlc_df.index
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=_ROW_HEIGHTS,
        subplot_titles=tuple(t.format(title=title) for t in _PANEL_TITLES),
    )
    n_titles = len(fig.layout.annotations)

    # Row 1: K 線 + 買賣訊號標記 + 持有底色
    fig.add_trace(go.Candlestick(
        x=dates, open=ohlc_df['open'], high=ohlc_df['high'], low=ohlc_df['low'], close=ohlc_df['close'],
        name='K 線',
        increasing_line_color=_C['buy'], decreasing_line_color=_C['sell'],
        increasing_fillcolor=_C['buy'], decreasing_fillcolor=_C['sell'],
        showlegend=False,
    ), row=1, col=1)
    pad = (ohlc_df['high'] - ohlc_df['low']).mean() * 0.8
    buy_days, sell_days = sig.index[sig['entry']], sig.index[sig['exit']]  # 訊號日，與明細表的訊號欄一致
    fig.add_trace(go.Scatter(
        x=buy_days, y=ohlc_df.loc[buy_days, 'low'] - pad, mode='markers', name='買進訊號',
        marker=dict(symbol='triangle-up', size=12, color=_C['buy'], line=dict(width=1, color='white')),
        hovertemplate='🔴 買進訊號（次日成交）<extra></extra>', showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=sell_days, y=ohlc_df.loc[sell_days, 'high'] + pad, mode='markers', name='賣出訊號',
        marker=dict(symbol='triangle-down', size=12, color=_C['sell'], line=dict(width=1, color='white')),
        hovertemplate='🟢 賣出訊號（次日成交）<extra></extra>', showlegend=False,
    ), row=1, col=1)

    # Row 2: 分數柱（hover 顯示各項分數）
    fig.add_trace(go.Bar(
        x=dates, y=comp['total'], name='分數',
        marker_color=_tri_color(sig['score_buy'], sig['score_sell']), showlegend=False,
        customdata=comp[['ma_score', 'di_score', 'dif_score', 'macd_score', 'breadth_score', 'options_score']]
                   .assign(kd=[_kd_cell(k, d) for k, d in zip(comp['k_dir'], comp['d_dir'])]).to_numpy(),
        hovertemplate=(
            '總分 %{y}<br>均線 %{customdata[0]}（KD %{customdata[6]}）｜DMI %{customdata[1]}｜'
            'DIF %{customdata[2]}｜MACD %{customdata[3]}｜現貨 %{customdata[4]}｜選擇權 %{customdata[5]}<extra></extra>'
        ),
    ), row=2, col=1)
    _threshold_lines(fig, 2, (SCORE_BUY, 'dash', f'買 > {_signed(SCORE_BUY)}', 'top right'),
                     (SCORE_SELL, 'dot', f'賣 < {_signed(SCORE_SELL)}', 'bottom right'))

    # Row 3: 現貨檔數差柱
    fig.add_trace(go.Bar(
        x=dates, y=comp['breadth_diff'], name='現貨檔數差',
        marker_color=_tri_color(sig['breadth_buy'], sig['breadth_sell']), showlegend=False,
        hovertemplate='檔數差 %{y:+d}<extra></extra>',
    ), row=3, col=1)
    _threshold_lines(fig, 3, (BREADTH_BUY, 'dash', f'買 > {_signed(BREADTH_BUY)}', 'top right'),
                     (BREADTH_SELL, 'dot', f'賣 < {_signed(BREADTH_SELL)}', 'bottom right'))

    # Row 4: 選擇權 P/C：當月（實線，點依買賣條件著色）與遠月（虛線）
    fig.add_trace(go.Scatter(
        x=dates, y=comp['pcr_far'], mode='lines', name='遠月 P/C',
        line=dict(color=_C['far'], width=1.5, dash='dash'),
        hovertemplate='遠月 %{y:.1f}%<extra></extra>', showlegend=False,
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=dates, y=comp['pcr_near'], mode='lines+markers', name='當月 P/C',
        line=dict(color=_C['near'], width=1.5),
        marker=dict(size=6, color=_tri_color(sig['options_buy'], sig['options_sell'])),
        hovertemplate='當月 %{y:.1f}%<extra></extra>', showlegend=False,
    ), row=4, col=1)
    _threshold_lines(fig, 4, (PCR_TRADE, 'dash', f'{PCR_TRADE}%', 'top right'))

    # Row 5: 技術面三列（3 日線、OSC、KD）方向色塊
    z = [sig[c].astype(int).tolist() if c == 'kd_dir_tech' else comp[c].astype(int).tolist() for c, _ in _TECH_ROWS]
    text = [[_TECH_HOVER[c][v] for v in row] for (c, _), row in zip(_TECH_ROWS, z)]
    fig.add_trace(go.Heatmap(
        x=dates, y=[label for _, label in _TECH_ROWS], z=z, text=text,
        colorscale=_TECH_COLORSCALE, zmin=-1, zmax=1, showscale=False, xgap=1, ygap=2,
        hovertemplate='%{text}<extra></extra>', name='技術面',
    ), row=5, col=1)

    # 持有底色貫穿五個面板：add_vrect(row='all') 只加到已經有 trace 的子圖，所以要等五個面板都畫完才加
    half_day = timedelta(hours=12)
    for start, end in _holding_runs(sig):
        fig.add_vrect(x0=start - half_day, x1=end + half_day, row='all', col=1,
                      fillcolor=_C['hold_band'], line_width=0, layer='below')

    # Layout
    fig.update_layout(
        plot_bgcolor='white',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT, color=COLOR['text_secondary'], size=12),
        margin=dict(l=60, r=56, t=36, b=20),
        xaxis_rangeslider_visible=False,
        hovermode='x unified',
        hoverlabel=dict(bgcolor='white', font_size=12),
        dragmode=False,  # 鎖定圖表：禁止拖曳縮放，避免誤觸
        bargap=0.25,
    )

    # 隱藏非交易日：bounds 排除週末，values 只列舉 weekday 假日（颱風假等）
    bdays = pd.date_range(dates.min(), dates.max(), freq='B')
    holidays = bdays.difference(dates)
    axis_style = dict(
        showgrid=True, gridcolor=COLOR['border'], zeroline=False,
        tickfont=dict(size=11, color=COLOR['text_muted']), linecolor=COLOR['border'],
        fixedrange=True,  # 鎖定座標軸範圍
    )
    fig.update_xaxes(
        **axis_style,
        rangebreaks=[dict(bounds=['sat', 'mon']), dict(values=[d.strftime('%Y-%m-%d') for d in holidays])],
    )
    fig.update_yaxes(**axis_style)
    fig.update_yaxes(showgrid=False, row=5, col=1)

    # 面板標題靠左、小字（只動 make_subplots 產生的標題，不動門檻線的註記）
    for ann in fig.layout.annotations[:n_titles]:
        ann.update(font=dict(size=12, color=COLOR['text_muted']), x=0, xanchor='left')
    return fig


# ── Page layout ────────────────────────────────────────────────────────────────

_RULE_TEXT = (
    f'買進 = 分數（總分 > {_signed(SCORE_BUY)}）且（現貨（檔數差 > {_signed(BREADTH_BUY)}）或 選擇權（當月 P/C > {PCR_TRADE}% 且 當月 > 遠月））'
    '且 技術面向上（3 日線↑ 且 OSC↑ 且 K > D 且 K↑）；'
    f'賣出 = （分數（總分 < {_signed(SCORE_SELL)}）或 現貨（檔數差 < {_signed(BREADTH_SELL)}）或 選擇權（當月 P/C < {PCR_TRADE}%））'
    '且 技術面向下（3 日線↓ 且 OSC↓ 且 K < D 且 K↓）。其餘日子維持前一日狀態。'
    '訊號為收盤資料，次一交易日成交；分數、3 日線、OSC、KD 以所選標的的 K 線計算，現貨與選擇權兩個標的相同。'
)

layout = html.Div([
    # ── Control bar ──────────────────────────────────────────────────────────
    html.Div([
        dbc.Container([
            dbc.Row([
                dbc.Col(
                    dcc.Dropdown(
                        id='mr-market-dropdown',
                        options=[{'label': v['label'], 'value': k} for k, v in _MARKET_CONFIG.items()],
                        value='TAIEX',
                        clearable=False,
                        style={'width': '240px', 'fontSize': '14px'},
                    ),
                    width='auto', className='d-flex align-items-center',
                ),
                dbc.Col(
                    dbc.RadioItems(
                        id='mr-period-selector',
                        options=[{'label': k, 'value': k} for k in _PERIOD_DAYS],
                        value=_DEFAULT_PERIOD,
                        inputClassName='btn-check',
                        labelClassName='btn btn-outline-secondary btn-sm',
                        labelCheckedClassName='active',
                        inline=True,
                    ),
                    width='auto', className='d-flex align-items-center',
                ),
            ], className='g-2 align-items-center'),
        ], fluid=True),
    ], style={
        'backgroundColor': 'white',
        'borderBottom': f"1px solid {COLOR['border']}",
        'padding': '12px 0',
        'position': 'sticky', 'top': 0, 'zIndex': 100,
    }),

    # ── Main content ──────────────────────────────────────────────────────────
    dbc.Container([
        dbc.Row([
            dbc.Col(html.Div(id='mr-kpi-date'), xs=6, lg=3),
            dbc.Col(html.Div(id='mr-kpi-state'), xs=6, lg=3),
            dbc.Col(html.Div(id='mr-kpi-signal'), xs=6, lg=3),
            dbc.Col(html.Div(id='mr-kpi-score'), xs=6, lg=3),
        ], className='g-2 mt-2'),

        dbc.Card([
            dbc.CardBody(
                dcc.Graph(
                    id='mr-main-chart',
                    config={'displayModeBar': False, 'scrollZoom': False},
                    style={'height': '960px'},
                ),
                style={'padding': '8px'},
            ),
        ], style={**CARD_STYLE, 'marginTop': '12px'}),

        dbc.Card([
            dbc.CardBody([
                html.Div('買賣訊號明細', style={
                    'fontSize': '14px', 'fontWeight': '600',
                    'color': COLOR['text_heading'], 'margin': '4px 0 2px 8px',
                }),
                html.Div(_RULE_TEXT, style={'fontSize': '11px', 'color': COLOR['text_muted'], 'margin': '0 0 8px 8px'}),
                html.Div(id='mr-signal-table'),
            ], style={'padding': '8px'}),
        ], style={**CARD_STYLE, 'marginTop': '12px'}),

        dbc.Card([
            dbc.CardBody([
                html.Div('分數明細', style={
                    'fontSize': '14px', 'fontWeight': '600',
                    'color': COLOR['text_heading'], 'margin': '4px 0 2px 8px',
                }),
                html.Div(
                    '均線分：三條均線都站上 +2、都未站上 −2；站上 MA5·10 未站上 MA20、或未站上 MA5 但站上 MA10·20，'
                    '要 K、D 同步上升才 +1；僅站上 MA20 要 K、D 同步下降才 −1（KD 欄為 K、D 方向）。'
                    '均線分 + DMI分 = 小計；小計 < 5 時 DIF／MACD 下彎各 −1，小計 > −5 時上彎各 +1'
                    '（箭頭為方向、數字為實際計分）；'
                    f'現貨 = 台灣50 + 中型100（市值前 {TOP_N} 檔模擬）中 5／10／20 日均線同時向上減同時向下的檔數'
                    f'（還原價），> +{BREADTH_THRESHOLD} 為 +1、< −{BREADTH_THRESHOLD} 為 −1。'
                    '選擇權 = 台指選擇權未平倉量 P/C（賣權 ÷ 買權；當月 = 最近未到期月契約、'
                    f'遠月 = 其餘月契約合計，週契約不計）：當月 > {PCR_NEAR_LONG}% 且 > 遠月 +1、< {PCR_NEAR_SHORT}% −1、'
                    f'> {PCR_NEAR_STRONG}% 再 +1；遠月 > {PCR_FAR_SHORT}% 且 > 當月 −1。'
                    '+DI／−DI 與 P/C 以未四捨五入的原值計分，顯示值剛好等於門檻時以原值為準。',
                    style={'fontSize': '11px', 'color': COLOR['text_muted'], 'margin': '0 0 8px 8px'},
                ),
                html.Div(id='mr-detail-table'),
            ], style={'padding': '8px'}),
        ], style={**CARD_STYLE, 'margin': '12px 0 24px'}),

    ], fluid=True),
])


# ── Callbacks ──────────────────────────────────────────────────────────────────

def _state_card(sig_all: pd.DataFrame) -> dbc.Card:
    """目前狀態卡：持有中／空手（以成交日計），以及這個狀態從哪一天開始、持續幾個交易日。"""
    holding = sig_all['position'].dropna()
    if holding.empty:
        return kpi_card('目前狀態', '—', subtitle='尚無現貨資料，無法判定')
    cur = holding.iloc[-1]
    changed = holding[holding != cur]
    since_idx = holding.index.get_loc(changed.index[-1]) + 1 if not changed.empty else 0
    since = holding.index[since_idx]
    n_days = len(holding) - since_idx
    label = '持有中' if cur == 1.0 else '空手'
    return kpi_card('目前狀態', f'{"🔴" if cur == 1.0 else "⚪"} {label}',
                    subtitle=f'自 {since:%Y-%m-%d} 起（{n_days} 個交易日，以成交日計）｜持有 = 底色區間')


def _signal_card(last: pd.Series) -> dbc.Card:
    """今日訊號卡：進場／出場日顯示買進／賣出，其餘顯示維持；副標列出四個維度今天的狀態。"""
    signal = _signal_of(last)
    if last['entry'] or last['exit']:
        value, note = _SIGNAL_TEXT[signal], '次一交易日成交'
    else:
        value = '⚪ 維持' + ('持有' if last['holding'] == 1.0 else '空手')
        note = {1: '買進條件成立但已持有', -1: '賣出條件成立但已空手', 0: '買進、賣出條件都未成立'}[signal]
    parts = [
        f'分數 {_COND_TEXT[_cond(last["score_buy"], last["score_sell"])]}',
        f'現貨 {_COND_TEXT[_cond(last["breadth_buy"], last["breadth_sell"])]}',
        f'選擇權 {_COND_TEXT[_cond(last["options_buy"], last["options_sell"])]}',
        f'技術面 {_TECH_TEXT[int(last["tech"])]}',
    ]
    return kpi_card('今日訊號', value, subtitle=f'{note}｜' + '｜'.join(parts))


@callback(
    Output('mr-main-chart', 'figure'),
    Output('mr-signal-table', 'children'),
    Output('mr-detail-table', 'children'),
    Output('mr-kpi-date', 'children'),
    Output('mr-kpi-state', 'children'),
    Output('mr-kpi-signal', 'children'),
    Output('mr-kpi-score', 'children'),
    Input('mr-market-dropdown', 'value'),
    Input('mr-period-selector', 'value'),
)
def update_chart(market, period):
    """依 period 截切日期，繪製五行圖表並產生兩張明細表與四張卡片。"""
    cache = _page_cache.data  # 取快照：整個 callback 只讀這一份，不受背景重算影響
    cached = cache['markets'][market]
    updated = cache['updated']
    cfg = _MARKET_CONFIG[market]

    # Date filter（以最新交易日往前推算）
    days = _PERIOD_DAYS.get(period, _PERIOD_DAYS[_DEFAULT_PERIOD])
    cutoff = cached['ohlc'].index[-1] - timedelta(days=days)
    ohlc_df = cached['ohlc'].loc[cutoff:]
    comp = cached['components'].loc[cutoff:]
    sig = cached['signals'].loc[cutoff:]

    fig = _figure(ohlc_df, comp, sig, cfg['title'])

    last = cached['signals'].iloc[-1]
    last_date = cached['ohlc'].index[-1].strftime('%Y-%m-%d')
    kpi_date = kpi_card('訊號日（收盤資料）', last_date,
                        subtitle=f'供下一交易日操作參考｜資料更新：{updated}（{REFRESH_LABEL}）')
    kpi_state = _state_card(cached['signals'])
    kpi_signal = _signal_card(last)
    kpi_score = kpi_card('當前分數', _signed(cached['components']['total'].iloc[-1]),
                         subtitle='範圍 -11 ~ +11（均線（含 KD 確認）+ DMI + MACD + 現貨 + 選擇權）')

    return (fig, _signal_table(comp, sig, market), _detail_table(comp, market),
            kpi_date, kpi_state, kpi_signal, kpi_score)
