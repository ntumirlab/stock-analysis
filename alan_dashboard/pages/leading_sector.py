"""
領先潛力族群頁面
================
依七項條件篩選個股，以證交所產業分類呈現「族群家數分布」，
並提供 date picker 瀏覽歷史分布。

篩選條件（1、4、5、6、7 為 AND；2 與 3 之間為 OR）：
    1. 收盤價 >= 480 天新高 * 92%（新高取盤中最高價，非收盤新高）
    2. 營益率增 12%  + 買超排行前 40 檔
    3. 營益率增 0.1% + 買超排行前 20 檔
    4. 60 日均線乖離 < 28%
    5. 120 日均線乖離 < 45%
    6. 收盤價 <= 近 15 天最低價 * 132%
    7. 成交金額（未還原收盤價 x 成交股數）> 3,000 萬

價格一律使用還原價格（etl:adj_close / etl:adj_high / etl:adj_low），
成交金額除外（與策略一致，以未還原的 price:收盤價 x price:成交股數 計算），
買超排行與營益率增邏輯與 strategy_class.alan_tw_strategy_base 一致：
    - 買超排行：外資 / 投信 / 自營商 / 主力（top15 分點）四者擇一（OR 聯集），
      各以「買賣超股數 ÷ 發行股數」之 1 日 / 2 日累計 / 3 日累計
      全市場排名進前 N 檔（主力另須達絕對比例門檻）
    - 營益率增：本季營益率 > 前一季營益率 * 門檻
"""

from datetime import timedelta

import dash
from dash import dcc, html, dash_table, Input, Output, State, callback, ctx
from dash.dash_table.Format import Format, Scheme, Sign
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import pandas as pd
from finlab import data

from alan_dashboard.cache import PageCache, REFRESH_LABEL
from alan_dashboard.theme import COLOR, FONT, CARD_STYLE, kpi_card

dash.register_page(__name__, path='/leading-sector', name='領先潛力族群',
                   title='領先潛力族群', order=1)

# ── Constants ─────────────────────────────────────────────────────────────────

# 類股色盤：依「當日」類股柱順序（家數多→少）逐一指派，同一畫面相鄰不重色，
# 單日類股超過 12 個才會循環重複；顏色不跨日期固定，類股身分以座標軸標籤為準
_PALETTE = [
    '#2a78d6',  # blue
    '#eb6834',  # orange
    '#1baf7a',  # aqua
    '#4a3aa7',  # violet
    '#eda100',  # yellow
    '#e34948',  # red
    '#0e7f8c',  # teal
    '#e87ba4',  # magenta
    '#008300',  # green
    '#91622f',  # brown
    '#64748b',  # slate
    '#b3437a',  # plum
]

# 條件參數
_NEW_HIGH_DAYS = 480
_NEW_HIGH_PCT = 0.92
_BIAS60_MAX = 0.28
_BIAS120_MAX = 0.45
_LOW_RATIO_DAYS = 15
_LOW_RATIO_MAX = 1.32
# 流動性門檻：與 strategy_class/alan_tw_strategy_base.py 的 min_amount 一致
_MIN_AMOUNT = 30_000_000
_COND2 = {'op_growth': 1.12,  'top_n': 40, 'label': '營益率增12%+買超前40'}
_COND3 = {'op_growth': 1.001, 'top_n': 20, 'label': '營益率增0.1%+買超前20'}

# 主力（top15 分點）買超比例絕對門檻，與 Alan 策略一致
_MAIN_FORCE_MIN = {1: 0.0008, 2: 0.0015, 3: 0.0025}

# 儀表板可瀏覽的歷史範圍：最新交易日往前一年
_HISTORY_DAYS = 365
# 計算起點再往前推的暖身期（日曆日）：需涵蓋 480 交易日 rolling 視窗（約 690 日曆日）
_WARMUP_DAYS = 800

_CHIP_SOURCES = ('外資', '投信', '自營商', '主力')

_DATASETS = {
    'close': 'price:收盤價',
    'adj_close': 'etl:adj_close',
    'adj_high': 'etl:adj_high',
    'adj_low': 'etl:adj_low',
    'volume': 'price:成交股數',
    'operating_margin': 'fundamental_features:營業利益率',
    'foreign': 'institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)',
    'trust': 'institutional_investors_trading_summary:投信買賣超股數',
    'dealer': 'institutional_investors_trading_summary:自營商買賣超股數(自行買賣)',
    'shares_outstanding': 'internal_equity_changes:發行股數',
    'top15_buy': 'etl:broker_transactions:top15_buy',
    'top15_sell': 'etl:broker_transactions:top15_sell',
    'security_categories': 'security_categories',
}

# 明細表欄位：數值欄存數值、顯示交給 Format，排序才會按大小
#（DataTable 的 native 排序直接比對 data 裡的原始值，字串會變成字典序）
_FMT_PRICE = Format(precision=2, scheme=Scheme.fixed, nully='—')
_FMT_RATIO = Format(precision=2, scheme=Scheme.fixed, nully='—')
_FMT_PCT = Format(precision=1, scheme=Scheme.percentage, nully='—')
_FMT_PCT_SIGNED = Format(sign=Sign.positive, precision=1, scheme=Scheme.percentage, nully='—')
_FMT_AMOUNT = Format(precision=2, scheme=Scheme.fixed, nully='—')

# (欄位 id, 顯示名稱, 型別, 顯示格式)
_TABLE_COLUMNS = [
    ('stock_id', '代號', 'text', None),
    ('name', '名稱', 'text', None),
    ('category', '類股', 'text', None),
    ('close', '收盤價(未還原)', 'numeric', _FMT_PRICE),
    ('high_ratio', '收盤/480日高', 'numeric', _FMT_PCT),
    ('bias60', '60日乖離', 'numeric', _FMT_PCT_SIGNED),
    ('bias120', '120日乖離', 'numeric', _FMT_PCT_SIGNED),
    ('low_ratio', '收盤/15日低', 'numeric', _FMT_RATIO),
    ('amount_e8', '成交金額(億)', 'numeric', _FMT_AMOUNT),
    ('matched', '符合條件', 'text', None),
    ('sources', '買超來源', 'text', None),
]

_CONDITION_NOTE = (
    '條件：收盤 ≥ 480日高×92%｜（營益率增12%+買超前40 或 營益率增0.1%+買超前20）'
    '｜60日乖離 < 28%｜120日乖離 < 45%｜收盤 ≤ 15日低×132%（還原價）'
    '｜成交金額 > 3,000萬'
)


# ── Screen computation ─────────────────────────────────────────────────────────

def _load_inputs() -> dict:
    """拉取所有 FinLab 資料集（未到期時直接讀本機快取）。"""
    with data.universe(market='TSE_OTC'):
        inputs = {key: data.get(name) for key, name in _DATASETS.items()
                  if key != 'security_categories'}
    inputs['security_categories'] = data.get(_DATASETS['security_categories'])
    return inputs


def _chip_rank_masks(inputs: dict, compute_start: str, top_ns):
    """計算各買超來源進前 N 檔的條件。

    Returns:
        dict: {top_n: {source: bool DataFrame}}
    """
    foreign = inputs['foreign']
    trust = inputs['trust']
    dealer = inputs['dealer']
    shares_outstanding = inputs['shares_outstanding']
    # finlab 2.x 將分點資料載為 nullable Int64，rank() 會 TypeError，統一轉 float64
    top15_buy = inputs['top15_buy'].astype('float64')
    top15_sell = inputs['top15_sell'].astype('float64')

    main_force_shares = (top15_buy - top15_sell) * 1000

    # 發行股數為事件型資料（增減資基準日常為非交易日），相除對齊時會產生
    # ffill 幽靈列；rolling 累計按列數取窗會把前一交易日重複計入，
    # 故先將各比例鎖回分子（買賣超資料）的交易日索引
    ratios = {
        '外資': (foreign / shares_outstanding).reindex(foreign.index),
        '投信': (trust / shares_outstanding).reindex(trust.index),
        '自營商': (dealer / shares_outstanding).reindex(dealer.index),
        '主力': (main_force_shares / shares_outstanding).reindex(top15_buy.index),
    }

    masks = {n: {} for n in top_ns}
    for source, ratio in ratios.items():
        ratio = ratio.loc[compute_start:]
        windows = {1: ratio, 2: ratio.rolling(2).sum(), 3: ratio.rolling(3).sum()}
        ranks = {d: w.rank(axis=1, ascending=False) for d, w in windows.items()}

        for top_n in top_ns:
            conds = []
            for d in (1, 2, 3):
                cond = ranks[d] <= top_n
                if source == '主力':
                    cond = cond & (windows[d] > _MAIN_FORCE_MIN[d])
                conds.append(cond)
            masks[top_n][source] = conds[0] | conds[1] | conds[2]

    return masks


def compute_screen(inputs: dict) -> dict:
    """計算六項條件的篩選結果，回傳儀表板所需的快取資料。"""
    close = inputs['close']
    adj_close = inputs['adj_close']
    adj_high = inputs['adj_high']
    adj_low = inputs['adj_low']
    volume = inputs['volume']
    operating_margin = inputs['operating_margin']

    # 產業分類與名稱：security_categories 保留已下市股票的列（company_basic_info
    # 為當前快照、下市即消失），且現存股票的分類與簡稱經比對與 company_basic_info 完全一致
    sec_cat = inputs['security_categories'].set_index('stock_id')

    def _valid(series):
        # 過濾 NaN 與字串 'nan'（finlab 部分欄位以文字儲存缺值）
        return {k: v for k, v in series.items() if pd.notna(v) and str(v) != 'nan'}

    industry_map = _valid(sec_cat['category'])
    name_map = _valid(sec_cat['name'])

    # 可瀏覽範圍與計算起點皆以最新交易日動態推算
    latest = adj_close.index[-1]
    history_start = (latest - timedelta(days=_HISTORY_DAYS)).strftime('%Y-%m-%d')
    compute_start = (latest - timedelta(days=_HISTORY_DAYS + _WARMUP_DAYS)).strftime('%Y-%m-%d')

    close = close.loc[compute_start:]
    adj_close = adj_close.loc[compute_start:]
    adj_high = adj_high.loc[compute_start:]
    adj_low = adj_low.loc[compute_start:]
    volume = volume.loc[compute_start:]

    # 條件 1：收盤價 >= 480 天新高 * 92%（新高取「盤中最高價」而非收盤新高；還原價；與領先潛力族群策略一致）
    high_480 = adj_high.rolling(_NEW_HIGH_DAYS).max()
    # 比較用「收盤 ≥ 最高價 × 門檻」，與策略（alan_tw_strategy_base）的乘法寫法相同；
    # 若改成「收盤 ÷ 最高價 ≥ 門檻」，剛好落在門檻上的價格會因浮點誤差（如 20.70/22.50 = 0.91999…）
    # 被誤判為不符，兩邊結果不一致。high_ratio 僅供表格與 hover 顯示
    cond1 = adj_close >= high_480 * _NEW_HIGH_PCT
    high_ratio = adj_close / high_480

    # 條件 2 / 3：營益率增 + 買超排行（營益率為季頻，與日頻條件以 FinlabDataFrame 自動對齊）
    fund12 = operating_margin > (operating_margin.shift(1) * _COND2['op_growth'])
    fund001 = operating_margin > (operating_margin.shift(1) * _COND3['op_growth'])

    chip_masks = _chip_rank_masks(inputs, compute_start, top_ns=(_COND2['top_n'], _COND3['top_n']))
    src40 = chip_masks[_COND2['top_n']]
    src20 = chip_masks[_COND3['top_n']]
    chip40 = src40['外資'] | src40['投信'] | src40['自營商'] | src40['主力']
    chip20 = src20['外資'] | src20['投信'] | src20['自營商'] | src20['主力']

    cond2 = fund12 & chip40
    cond3 = fund001 & chip20

    # 條件 4 / 5：均線乖離上限（還原價）
    ma60 = adj_close.rolling(60).mean()
    ma120 = adj_close.rolling(120).mean()
    bias60 = (adj_close - ma60) / ma60
    bias120 = (adj_close - ma120) / ma120
    cond4 = bias60 < _BIAS60_MAX
    cond5 = bias120 < _BIAS120_MAX

    # 條件 6：收盤 ÷ 近 15 日最低價 <= 1.32（還原價）
    low_ratio = adj_close / adj_low.rolling(_LOW_RATIO_DAYS).min()
    cond6 = low_ratio <= _LOW_RATIO_MAX

    # 條件 7：成交金額門檻（與策略一致，以未還原收盤價 x 成交股數計算）
    amount = close * volume
    cond7 = amount > _MIN_AMOUNT

    signal = cond1 & (cond2 | cond3) & cond4 & cond5 & cond6 & cond7
    # 發行股數為事件型資料（日期不限交易日），條件對齊時索引會混入非交易日，
    # 且訊號值被 ffill 帶入而價格欄為 NaN；一律鎖回實際交易日（adj_close 的索引）
    signal = signal.reindex(adj_close.index.intersection(signal.index))
    signal = signal.fillna(False).astype(bool).loc[history_start:]

    def _align(df, fill=None):
        if fill is None:
            return df.reindex(index=signal.index, columns=signal.columns)
        return df.reindex(index=signal.index, columns=signal.columns, fill_value=fill)

    return {
        'signal': signal,
        'dates': [d.strftime('%Y-%m-%d') for d in signal.index],
        'cond2': _align(cond2, False),
        'cond3': _align(cond3, False),
        'src40': {s: _align(m, False) for s, m in src40.items()},
        'src20': {s: _align(m, False) for s, m in src20.items()},
        'detail': {
            'close': _align(close),
            'high_ratio': _align(high_ratio),
            'bias60': _align(bias60),
            'bias120': _align(bias120),
            'low_ratio': _align(low_ratio),
            'amount': _align(amount),
        },
        'industry': industry_map,
        'names': name_map,
    }


# 啟動時計算一次（FinLab 登入由 alan_dashboard/app.py 負責；失敗即讓 worker 啟動失敗）
_page_cache = PageCache('leading_sector', _load_inputs, compute_screen)
_page_cache.refresh()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _snap_date(cache: dict, date_str: str) -> str | None:
    """把任意日期貼齊到最近一個（<= 該日）的交易日；早於歷史起點回傳 None。"""
    dates = cache['dates']
    candidates = [d for d in dates if d <= date_str]
    return candidates[-1] if candidates else None


def _num(v) -> float | None:
    """轉為 float；缺值回傳 None，交給 Format 的 nully 顯示為「—」。"""
    return None if pd.isna(v) else float(v)


def _stock_rows(cache: dict, date_str: str) -> list[dict]:
    """整理指定交易日入選個股的明細（依類股家數多寡排序）。"""
    signal = cache['signal']
    row = signal.loc[date_str]
    stock_ids = [sid for sid, v in row.items() if bool(v)]

    rows = []
    for sid in stock_ids:
        category = cache['industry'].get(sid) or '未分類'
        matched = []
        sources = set()
        if bool(cache['cond2'].loc[date_str, sid]):
            matched.append(_COND2['label'])
            sources |= {s for s in _CHIP_SOURCES if bool(cache['src40'][s].loc[date_str, sid])}
        if bool(cache['cond3'].loc[date_str, sid]):
            matched.append(_COND3['label'])
            sources |= {s for s in _CHIP_SOURCES if bool(cache['src20'][s].loc[date_str, sid])}

        detail = cache['detail']
        amount = detail['amount'].loc[date_str, sid]
        rows.append({
            'stock_id': sid,
            'name': cache['names'].get(sid, sid),
            'category': category,
            'close': _num(detail['close'].loc[date_str, sid]),
            'high_ratio': _num(detail['high_ratio'].loc[date_str, sid]),
            'bias60': _num(detail['bias60'].loc[date_str, sid]),
            'bias120': _num(detail['bias120'].loc[date_str, sid]),
            'low_ratio': _num(detail['low_ratio'].loc[date_str, sid]),
            'amount_e8': _num(amount / 1e8 if pd.notna(amount) else amount),
            'matched': '、'.join(matched),
            'sources': '、'.join(s for s in _CHIP_SOURCES if s in sources),
        })

    # 類股依家數排序（多→少），同類股內依代號排序
    counts = pd.Series([r['category'] for r in rows]).value_counts()
    rows.sort(key=lambda r: (-counts[r['category']], r['category'], r['stock_id']))
    return rows


def _fmt(v, spec: str) -> str:
    """hover 文字用的格式化（表格欄位由 DataTable 的 Format 負責）。"""
    return '—' if v is None else format(v, spec)


def _build_figure(date_str: str, rows: list[dict]) -> go.Figure:
    """族群家數分布圖：x 為類股（依家數排序），每檔個股一個方塊堆疊。"""
    fig = go.Figure()

    if not rows:
        fig.update_layout(
            plot_bgcolor='white', paper_bgcolor='rgba(0,0,0,0)', height=420,
            annotations=[{'text': f'{date_str} 無符合條件的個股', 'showarrow': False,
                          'font': {'size': 16, 'color': COLOR['text_muted']}}],
            xaxis={'visible': False}, yaxis={'visible': False},
        )
        return fig

    counts = pd.Series([r['category'] for r in rows]).value_counts()
    categories = list(counts.index)  # 已依家數排序
    tick_labels = {c: f'{c}<br>({counts[c]} 檔)' for c in categories}
    # 顏色依當日柱順序指派：相鄰柱必不同色，超過色盤數才循環
    day_colors = {c: _PALETTE[i % len(_PALETTE)] for i, c in enumerate(categories)}

    for r in rows:
        cat = r['category']
        fig.add_trace(go.Bar(
            x=[tick_labels[cat]],
            y=[1],
            text=f"{r['name']}({r['stock_id']})",
            textposition='inside',
            insidetextanchor='middle',
            textfont={'color': 'white', 'size': 13, 'family': FONT},
            marker={'color': day_colors[cat],
                    'line': {'color': 'white', 'width': 2}},
            customdata=[[r['name'], r['stock_id'], _fmt(r['close'], '.2f'),
                         _fmt(r['bias60'], '+.1%'), _fmt(r['bias120'], '+.1%'),
                         _fmt(r['high_ratio'], '.1%'), _fmt(r['low_ratio'], '.2f'),
                         _fmt(r['amount_e8'], '.2f'),
                         r['matched'], r['sources']]],
            hovertemplate=(
                '<b>%{customdata[0]}（%{customdata[1]}）</b><br>'
                '收盤價(未還原)：%{customdata[2]}<br>'
                '60日乖離：%{customdata[3]}｜120日乖離：%{customdata[4]}<br>'
                '收盤/480日高：%{customdata[5]}｜收盤/15日低：%{customdata[6]}<br>'
                '成交金額：%{customdata[7]} 億<br>'
                '符合條件：%{customdata[8]}<br>'
                '買超來源：%{customdata[9]}<extra></extra>'
            ),
            showlegend=False,
        ))

    max_count = int(counts.max())
    for cat in categories:
        fig.add_annotation(
            x=tick_labels[cat], y=counts[cat], yshift=10,
            text=f'<b>{counts[cat]} 檔</b>', showarrow=False,
            font={'size': 12, 'color': COLOR['text_secondary']},
        )

    fig.update_layout(
        barmode='stack',
        bargap=0.3,
        plot_bgcolor='white',
        paper_bgcolor='rgba(0,0,0,0)',
        font={'family': FONT, 'color': COLOR['text_secondary'], 'size': 12},
        margin={'l': 20, 'r': 20, 't': 30, 'b': 20},
        height=max(420, 64 * max_count + 140),
        yaxis={'visible': False, 'range': [0, max_count * 1.12], 'fixedrange': True},
        xaxis={
            'tickfont': {'size': 12, 'color': COLOR['text_secondary']},
            'linecolor': COLOR['border'],
            'fixedrange': True,
        },
        hoverlabel={'bgcolor': 'white', 'font_size': 12},
        dragmode=False,  # 鎖定圖表：禁止拖曳縮放，避免誤觸
    )
    return fig


# ── Page layout ────────────────────────────────────────────────────────────────

def layout():
    """以函式回傳 layout，讓 date picker 邊界每次進入頁面時取自最新快取。"""
    cache = _page_cache.data
    return html.Div([
        # ── Control bar ──────────────────────────────────────────────────────
        html.Div([
            dbc.Container([
                dbc.Row([
                    dbc.Col([
                        dbc.Button('‹', id='ls-prev-day-btn', color='light', size='sm',
                                   style={'border': f"1px solid {COLOR['border']}"}),
                        dcc.DatePickerSingle(
                            id='ls-date-picker',
                            date=cache['dates'][-1],
                            min_date_allowed=cache['dates'][0],
                            max_date_allowed=cache['dates'][-1],
                            display_format='YYYY-MM-DD',
                            style={'margin': '0 6px'},
                        ),
                        dbc.Button('›', id='ls-next-day-btn', color='light', size='sm',
                                   style={'border': f"1px solid {COLOR['border']}"}),
                    ], width='auto', className='d-flex align-items-center'),
                ], className='g-2 align-items-center'),
                html.Div(_CONDITION_NOTE, style={
                    'fontSize': '11px', 'color': COLOR['text_muted'], 'marginTop': '6px',
                }),
            ], fluid=True),
        ], style={
            'backgroundColor': 'white',
            'borderBottom': f"1px solid {COLOR['border']}",
            'padding': '12px 0',
            'position': 'sticky', 'top': 0, 'zIndex': 100,
        }),

        # ── Main content ─────────────────────────────────────────────────────
        dbc.Container([
            dbc.Row([
                dbc.Col(html.Div(id='ls-kpi-date'), width=4),
                dbc.Col(html.Div(id='ls-kpi-stocks'), width=4),
                dbc.Col(html.Div(id='ls-kpi-groups'), width=4),
            ], className='g-2 mt-2'),

            dbc.Card([
                dbc.CardBody([
                    html.Div('族群家數分布', style={
                        'fontSize': '14px', 'fontWeight': '600',
                        'color': COLOR['text_heading'], 'margin': '4px 0 0 8px',
                    }),
                    dcc.Graph(id='ls-sector-chart', config={'displayModeBar': False}),
                ], style={'padding': '8px'}),
            ], style={**CARD_STYLE, 'marginTop': '12px'}),

            dbc.Card([
                dbc.CardBody([
                    html.Div('入選個股明細', style={
                        'fontSize': '14px', 'fontWeight': '600',
                        'color': COLOR['text_heading'], 'margin': '4px 0 2px 8px',
                    }),
                    html.Div('條件與各比率皆以還原價計算（成交金額除外）；'
                             '收盤價欄為當日實際（未還原）收盤價',
                             style={'fontSize': '11px', 'color': COLOR['text_muted'],
                                    'margin': '0 0 8px 8px'}),
                    html.Div(id='ls-stock-table'),
                ], style={'padding': '8px'}),
            ], style={**CARD_STYLE, 'margin': '12px 0 24px'}),
        ], fluid=True),
    ])


# ── Callbacks ──────────────────────────────────────────────────────────────────

@callback(
    Output('ls-date-picker', 'date'),
    Input('ls-prev-day-btn', 'n_clicks'),
    Input('ls-next-day-btn', 'n_clicks'),
    State('ls-date-picker', 'date'),
    prevent_initial_call=True,
)
def shift_date(_prev, _next, current):
    """‹ › 按鈕沿交易日移動。"""
    cache = _page_cache.data
    dates = cache['dates']
    # str(... or '')：防範 DatePicker 回傳 None 或 date 物件
    snapped = _snap_date(cache, str(current or '')[:10]) or dates[0]
    idx = dates.index(snapped)
    if ctx.triggered_id == 'ls-prev-day-btn':
        idx = max(0, idx - 1)
    else:
        idx = min(len(dates) - 1, idx + 1)
    return dates[idx]


@callback(
    Output('ls-sector-chart', 'figure'),
    Output('ls-stock-table', 'children'),
    Output('ls-kpi-date', 'children'),
    Output('ls-kpi-stocks', 'children'),
    Output('ls-kpi-groups', 'children'),
    Input('ls-date-picker', 'date'),
)
def update_view(picked):
    """依選定日期重繪族群分布與個股明細。"""
    cache = _page_cache.data  # 取快照：整個 callback 只讀這一份，不受背景重算影響
    # str(... or '')：防範 DatePicker 回傳 None 或 date 物件
    date_str = _snap_date(cache, str(picked or '')[:10]) or cache['dates'][0]
    rows = _stock_rows(cache, date_str)
    fig = _build_figure(date_str, rows)

    n_groups = len({r['category'] for r in rows})
    kpi_date = kpi_card('訊號日（收盤資料）', date_str,
                        subtitle=f"供下一交易日操作參考｜資料更新：{cache['updated']}（{REFRESH_LABEL}）")
    kpi_stocks = kpi_card('入選檔數', f'{len(rows)} 檔')
    kpi_groups = kpi_card('類股族群數', f'{n_groups} 個',
                          subtitle='依證交所產業分類')

    columns = []
    for cid, name, ctype, fmt in _TABLE_COLUMNS:
        col = {'name': name, 'id': cid, 'type': ctype}
        if fmt is not None:
            col['format'] = fmt
        columns.append(col)

    table = dash_table.DataTable(
        data=rows,
        columns=columns,
        sort_action='native',
        style_table={'overflowX': 'auto'},
        style_cell={
            'fontFamily': FONT, 'fontSize': '13px', 'padding': '6px 10px',
            'textAlign': 'center', 'color': COLOR['text_secondary'],
        },
        style_header={
            'fontWeight': '600', 'backgroundColor': '#f9fafb',
            'color': COLOR['text_heading'],
            'borderBottom': f"1px solid {COLOR['border']}",
        },
        style_data={'borderBottom': f"1px solid {COLOR['border']}"},
    )

    return fig, table, kpi_date, kpi_stocks, kpi_groups
