"""多空轉折模型：市值前 150 檔成分、審核時程、現貨檔數差、選擇權 P/C（純 pandas，不需 finlab／ta-lib）。

指標計算與總分組合需要 ta-lib 與 strategy_class，放在 tests/integration/test_market_regime_components.py。
"""

import numpy as np
import pandas as pd

from strategy_class.market_regime_model import (
    _direction,
    breadth_score, listed_common_stocks, ma_direction_breadth, ma_score, review_schedule, top_n_membership,
    options_score, trade_signals, txo_put_call_ratio,
)


def test_listed_common_stocks_filters_market_and_ids():
    cat = pd.DataFrame({
        'stock_id': ['2330', '0050', '2881A', '910861', '9103', '9151', '7610', '6488', '00631L'],
        'name':     ['台積電', '元大台灣50', '富邦特', '神隆', '美德醫療-DR', '旺旺', '聯友金屬-創', '環球晶',
                     '元大台灣50正2'],
        'category': ['半導體業', 'domestic_etf', '金融保險業', '存託憑證', '存託憑證', '存託憑證', '其他',
                     '半導體業', 'domestic_etf'],
        'market':   ['sii', 'etf', 'sii', 'sii', 'sii', 'sii', 'sii', 'otc', 'etf'],
    })
    # 排除 ETF、特別股、存託憑證（含 4 碼與名稱沒有 -DR 的舊 TDR）、創新板、上櫃
    assert listed_common_stocks(cat) == ['2330']


def test_review_schedule_cutoff_and_effective_dates():
    days = pd.bdate_range('2025-01-01', '2025-12-31')  # 不含假日，僅驗證時程規則
    sched = [(c.strftime('%m-%d'), e.strftime('%m-%d')) for c, e in review_schedule(days)]
    # 3/6/9/12 月第三個星期五（3/21、6/20、9/19、12/19）後的下一個交易日生效；
    # 資料截止 = 生效星期一往前四週（2/24、5/26、8/25、11/24）
    assert sched == [('02-24', '03-24'), ('05-26', '06-23'), ('08-25', '09-22'), ('11-24', '12-22')]

    # 資料只到 9/17：9 月的審核 9/22 才生效，不列入；資料太短、連截止日都沒有時為空
    assert review_schedule(pd.bdate_range('2025-01-01', '2025-09-17'))[-1][1].strftime('%m-%d') == '06-23'
    assert review_schedule(pd.bdate_range('2025-09-01', '2025-09-30')) == []

    # 第三個星期五後的星期一放假：生效日順延到下一個交易日，截止日仍以名義星期一往前四週計
    days = pd.bdate_range('2025-05-01', '2025-07-31').drop(pd.Timestamp('2025-06-23'))
    assert [(c.strftime('%m-%d'), e.strftime('%m-%d')) for c, e in review_schedule(days)] == [('05-26', '06-24')]


def test_top_n_membership_follows_review_schedule_and_buffer_rules():
    days = pd.bdate_range('2025-05-01', '2025-12-31')
    mv = pd.DataFrame(index=days, columns=list('ABCD'), dtype=float)
    mv[:] = [[4, 3, 2, 1]] * len(days)          # 5/26 截止：A > B > C > D → 首次取前 2：{A, B}
    mv.loc['2025-08-01':] = [4, 2, 3, 1]        # 8/25 截止：A > C > B > D
    mv.loc['2025-11-01':] = [3, 2, 4, 1]        # 11/24 截止：C > A > B > D
    # n=2、納入門檻第 1 名、剔除門檻第 4 名
    member = top_n_membership(mv, list('ABCDZ'), n=2, entry_rank=1, exit_rank=4)

    assert not member.loc[:'2025-06-20'].any().any()                       # 首次生效日前無名單
    assert member.loc['2025-06-23'].tolist() == [True, True, False, False]  # 5/26 排名，6/23 生效
    # 9/22：C 第 2 名未達納入門檻、B 第 3 名未跌破剔除門檻 → 名單不變（緩衝）
    assert member.loc['2025-09-22'].tolist() == [True, True, False, False]
    # 12/22：C 升到第 1 名納入；A、B 未跌破第 4 名都保留 → 超出 2 檔，剔除排名最低的 B
    assert member.loc['2025-12-22'].tolist() == [True, False, True, False]
    assert member.loc['2025-12-19'].tolist() == [True, True, False, False]  # 生效前一交易日仍是舊名單
    assert list(member.columns) == list('ABCD')  # 不在市值資料裡的代號被忽略


def test_top_n_membership_refills_when_member_drops_below_exit_rank():
    days = pd.bdate_range('2025-05-01', '2025-09-30')
    mv = pd.DataFrame(index=days, columns=list('ABCD'), dtype=float)
    mv[:] = [[4, 3, 2, 1]] * len(days)
    mv.loc['2025-08-01':] = [4, 1, 3, 2]        # 8/25 截止：A > C > D > B，B 跌到第 4 名
    member = top_n_membership(mv, list('ABCD'), n=2, entry_rank=1, exit_rank=4)
    # B 剔除；C 第 2 名雖未達納入門檻，但為維持 2 檔由排名最高的非成分股遞補
    assert member.loc['2025-09-22'].tolist() == [True, False, True, False]


def test_ma_direction_breadth_counts_members_only():
    dates = pd.bdate_range('2025-01-01', periods=30)
    n = len(dates)
    close = pd.DataFrame({
        'UP':   np.arange(1, n + 1, dtype=float),          # 三條均線持續向上
        'DOWN': np.arange(n, 0, -1, dtype=float),          # 三條均線持續向下
        'FLAT': np.full(n, 10.0),                          # 均線持平：不計
        'OUT':  np.arange(1, n + 1, dtype=float),          # 向上但不是成分股
    }, index=dates)
    member = pd.DataFrame(True, index=dates, columns=['UP', 'DOWN', 'FLAT'])
    member['OUT'] = False
    diff = ma_direction_breadth(close, member)

    assert diff.iloc[-1] == 0            # UP(+1) 與 DOWN(−1) 抵銷，FLAT 與 OUT 不計
    member['DOWN'] = False
    assert ma_direction_breadth(close, member).iloc[-1] == 1
    assert ma_direction_breadth(close, member).iloc[:20].eq(0).all()  # MA20 暖身期間無值
    # 成分名單資料日比收盤價早（市值晚更新）：最後幾天沿用最近一次名單
    assert ma_direction_breadth(close, member.iloc[:-3]).iloc[-1] == 1
    # 當日個股收盤價尚未更新（全為 NaN）或只更新一部分（成分股 UP、FLAT 只剩一檔有價）：無值，而不是 0
    close.loc[dates[-1], 'UP'] = np.nan
    assert np.isnan(ma_direction_breadth(close, member).iloc[-1])
    close.iloc[-1] = np.nan
    assert np.isnan(ma_direction_breadth(close, member).iloc[-1])


def test_ma_direction_breadth_ignores_floating_point_noise():
    dates = pd.bdate_range('2025-01-01', periods=30)
    close = pd.DataFrame({'FLAT': np.full(len(dates), 100.0)}, index=dates)
    close.iloc[-1, 0] = 100.0 + 1e-11  # 均線變動 1e-12：浮點雜訊等級，應視為持平
    member = pd.DataFrame(True, index=dates, columns=['FLAT'])
    assert ma_direction_breadth(close, member).iloc[-1] == 0
    close.iloc[-1, 0] = 100.01  # 真的漲一檔：三條均線都向上
    assert ma_direction_breadth(close, member).iloc[-1] == 1


def test_direction_ignores_floating_point_noise():
    s = pd.Series([100.0, 100.0 + 1e-11, 100.0 + 1e-11 + 0.01, 100.0, 100.0])
    assert _direction(s).tolist() == [0, 0, 1, -1, 0]  # 無前值 0、雜訊 0、真漲 +1、真跌 −1、持平 0
    # 穿越零的指標：值接近 0 時只靠自身的相對門檻濾不掉雜訊，給基準值（指數 20000）才會視為持平
    z = pd.Series([1e-13, -1e-13, 0.0, 2.0])
    assert _direction(z).tolist() == [0, -1, 1, 1]
    assert _direction(z, scale=pd.Series([20000.0] * 4)).tolist() == [0, 0, 0, 1]
    assert _direction(z, scale=100.0).tolist() == [0, 0, 0, 1]


def test_ma_score_requires_kd_confirmation_for_one_point_cases():
    # 站上均線組合：全站上、5·10、10·20、僅 20、全未站上、僅 5（其他組合）
    a5  = pd.Series([True,  True,  False, False, False, True])
    a10 = pd.Series([True,  True,  True,  False, False, False])
    a20 = pd.Series([True,  False, True,  True,  False, False])
    up, down, mixed = pd.Series([1] * 6), pd.Series([-1] * 6), pd.Series([0] * 6)
    assert ma_score(a5, a10, a20, up).tolist() == [2, 1, 1, 0, -2, 0]      # KD 同步上升：+1 成立、−1 不成立
    assert ma_score(a5, a10, a20, down).tolist() == [2, 0, 0, -1, -2, 0]   # KD 同步下降：−1 成立、+1 不成立
    assert ma_score(a5, a10, a20, mixed).tolist() == [2, 0, 0, 0, -2, 0]   # K、D 不同向：±1 都不成立、±2 不看 KD


def test_breadth_score_threshold():
    diff = pd.Series([26, 25, 0, -25, -26])
    assert breadth_score(diff).tolist() == [1, 0, 0, 0, -1]


def _liquidity_rows(date, rows):
    """rows: (到期月份, 買賣權, 未沖銷部位)"""
    return pd.DataFrame({
        'symbol': 'TXO', 'date': pd.Timestamp(date),
        '到期月份(週別)': [r[0] for r in rows], '買賣權': [r[1] for r in rows],
        '履約價格': 20000.0, '未沖銷部位': [float(r[2]) for r in rows],
    })


def test_txo_put_call_ratio_splits_near_and_far_months_and_skips_weeklies():
    liq = pd.concat([
        _liquidity_rows('2026-09-15', [
            ('202609', '賣權', 80), ('202609', '買權', 100),      # 當月：80%
            ('202609W4', '賣權', 900), ('202609W4', '買權', 100),  # 週契約（週三）不計
            ('202609F4', '賣權', 900), ('202609F4', '買權', 100),  # 週契約（週二）不計
            ('202610', '賣權', 30), ('202610', '買權', 50),        # 遠月：(30+20)/(50+50)
            ('202612', '賣權', 20), ('202612', '買權', 50),
        ]),
        _liquidity_rows('2026-09-16', [                             # 9 月契約到期後：當月換成 10 月
            ('202610', '賣權', 75), ('202610', '買權', 100),
            ('202611', '賣權', 57), ('202611', '買權', 100),
            ('202612', '賣權', 0), ('202612', '買權', 0),          # 部位為 0 不影響加總
        ]),
        _liquidity_rows('2026-09-17', [('202610', '賣權', 10), ('202610', '買權', 0)]),  # 買權為 0：無值
    ], ignore_index=True)
    liq.loc[len(liq)] = {**liq.iloc[0].to_dict(), 'symbol': 'TEO', '未沖銷部位': 1e6}  # 其他商品不計

    out = txo_put_call_ratio(liq)

    assert out['near_month'].tolist() == ['202609', '202610', '202610']
    assert out['near_pcr'].round(2).tolist()[:2] == [80.0, 75.0]
    assert out['far_pcr'].round(2).tolist()[:2] == [50.0, 57.0]
    assert np.isnan(out.loc['2026-09-17', 'near_pcr']) and np.isnan(out.loc['2026-09-17', 'far_pcr'])


def test_options_score_rules_accumulate_and_ignore_missing():
    near = pd.Series([125.0, 85.0, 150.0, 150.0, 125.0, 95.0, 110.0, 100.0, np.nan, 130.0, 145.0])
    far  = pd.Series([100.0, 90.0, 120.0, 160.0, 130.0, 110.0, 115.0, 100.0, 110.0, np.nan, np.nan])
    # 125>120 且 >遠月 → +1；85<90 → −1；150：>120 且 >遠月 +1、>140 +1 → +2；
    # 150 但遠月 160：>120 條件因當月 < 遠月不成立、>140 +1、遠月 160>100 且 >當月 −1 → 0；
    # 125 但遠月 130：>120 不成立、遠月 130>100 且 >當月 → −1；
    # 95：遠月 110>100 且 >當月 → −1；110：遠月 115>100 且 >當月 → −1；100/100 皆不成立 → 0；
    # 當月無值：只有遠月條件且遠月 > NaN 不成立 → 0；
    # 遠月無值：當月 130 的 >120 條件需 >遠月、與 NaN 比較不成立 → 0；當月 145 的 >140 條件不看遠月 → +1
    assert options_score(near, far).tolist() == [1, -1, 2, 0, -1, -1, -1, 0, 0, 0, 1]


# ── 買賣訊號（情境二） ─────────────────────────────────────────────────────────

def _comp(n: int, **cols) -> pd.DataFrame:
    """合成 compute_components 的輸出：預設分數 0、檔數差 0、無 P/C、K > D 且全部向上；cols 覆寫個別欄位（list 長度 n）。"""
    base = {'total': 0, 'breadth_diff': 0.0, 'pcr_near': np.nan, 'pcr_far': np.nan,
            'k': 50.0, 'd': 40.0, 'k_dir': 1, 'ma3_dir': 1, 'osc_dir': 1}
    df = pd.DataFrame({c: [v] * n for c, v in base.items()}, index=pd.bdate_range('2026-01-05', periods=n))
    for c, v in cols.items():
        df[c] = v
    return df


def test_trade_signals_grouping_boundaries_and_state():
    tech_dn = {'k': 30.0, 'd': 40.0, 'k_dir': -1, 'ma3_dir': -1, 'osc_dir': -1}
    rows = [
        {'total': 1, 'breadth_diff': 10},                                    # 0 分數 = +1 不算 > +1：不買
        {'total': 2, 'breadth_diff': -5},                                    # 1 現貨 = −5 不算 > −5、無 P/C：不買
        {'total': 2, 'breadth_diff': -5, 'pcr_near': 120, 'pcr_far': 100},   # 2 選擇權成立（或）：買、進場
        {'total': 2, 'breadth_diff': 10, 'osc_dir': 0},                      # 3 技術面未同向：不買，狀態沿用（持有）
        {'total': 2, 'breadth_diff': 10},                                    # 4 再買：不算第二次進場
        {'total': -4, 'pcr_near': 110, **tech_dn},                           # 5 分數 = −4 不算 < −4、其他維度未成立：不賣
        {'total': -5, **tech_dn},                                            # 6 分數賣（或）：賣、出場
        {'total': -5, **tech_dn},                                            # 7 再賣：不算第二次出場
        {'breadth_diff': -30, **tech_dn},                                    # 8 現貨賣（或）：賣
        {'pcr_near': 90, 'pcr_far': 80, **tech_dn, 'k': 40.0},              # 9 K == D：技術面不算向下，不賣
        {'pcr_near': 90, 'pcr_far': 80, **tech_dn},                          # 10 選擇權賣（或）：賣
        {'total': 5, 'breadth_diff': 10},                                    # 11 買、進場
    ]
    comp = _comp(len(rows))
    for i, r in enumerate(rows):
        for c, v in r.items():
            comp.iloc[i, comp.columns.get_loc(c)] = v
    sig = trade_signals(comp)

    assert sig['buy'].tolist() == [i in (2, 4, 11) for i in range(12)]
    assert sig['sell'].tolist() == [i in (6, 7, 8, 10) for i in range(12)]
    assert sig['entry'].tolist() == [i in (2, 11) for i in range(12)]
    assert sig['exit'].tolist() == [i == 6 for i in range(12)]
    assert sig['holding'].tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    # 成交在次一交易日：部位從第 3 天到第 6 天（賣出訊號日的次日賣掉），買賣成交日各往後一天
    assert sig['position'].tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0]  # 起算第一天也是空手
    assert sig['entry_day'].tolist() == [i == 3 for i in range(12)]
    assert sig['exit_day'].tolist() == [i == 7 for i in range(12)]
    assert sig['kd_dir_tech'].iloc[9] == 0 and sig['options_sell'].iloc[9]  # K == D 只擋在技術面
    assert sig['tech'].tolist() == [1, 1, 1, 0, 1, -1, -1, -1, -1, 0, -1, 1]


def test_trade_signals_state_undefined_before_breadth_starts():
    comp = _comp(6, total=5, breadth_diff=[np.nan, np.nan, np.nan, 0.0, 0.0, 0.0],
                 pcr_near=[120.0] * 6, pcr_far=[100.0] * 6)
    sig = trade_signals(comp)
    assert sig['buy'].tolist() == [True] * 6  # 選擇權撐住買進條件，前三天也成立
    assert sig['holding'].isna().tolist() == [True, True, True, False, False, False]  # 檔數差開始前不判定
    assert sig['holding'].iloc[3:].tolist() == [1.0, 1.0, 1.0]
    assert sig['entry'].tolist() == [False, False, False, True, False, False]  # 從有檔數差的第一天空手起算
    assert sig['position'].tolist()[3:] == [0.0, 1.0, 1.0] and sig['position'].iloc[:3].isna().all()


def test_trade_signals_state_undefined_without_any_breadth():
    comp = _comp(4, total=5, breadth_diff=np.nan, pcr_near=[120.0] * 4, pcr_far=[100.0] * 4)
    sig = trade_signals(comp)
    assert sig['buy'].all()  # 條件本身成立（選擇權撐住）
    assert sig['holding'].isna().all() and not sig['entry'].any() and not sig['exit'].any()  # 但不判定狀態
