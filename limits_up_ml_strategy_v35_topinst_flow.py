# -*- coding: utf-8 -*-
"""
连板ML策略 - v35_ge2_topinst (walk-forward回测, 31特征含开盘价+龙虎榜2+席位3, [20260813]只买连板>=2, [20260814]加龙虎榜), 等仓5只 + 满仓单吊)
============================================================
Walk-forward: expanding train + 1个月 test 滚动窗口(每月训练一次), 全量回测 + Excel输出
  1. 等仓5只 - 每票20%，总仓位100%
  2. 满仓单吊 - 满仓一只
  仓位因子 f 恒=1.0。无未来函数(当日中位数fillna/当日ST口径/双键稳定排序/一字跌停锁仓)。
  卖出规则: 连板无限持有, 断板按准则卖(含一字跌停: 开盘=跌停→盘中打开则跌停价卖+当日锁仓, 全日封死则顺延)。
============================================================
"""

import os, time, random, datetime
MPL_DIR = "D:/quant/limit_up/data/.mplcache"
os.makedirs(MPL_DIR, exist_ok=True)
os.environ['MPLCONFIGDIR'] = MPL_DIR
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import xgboost as xgb

print("=" * 70)
print("连板ML策略 - v35 (等仓5只 + 满仓单吊)")
print("=" * 70)

DATA_DIR = "D:/quant/limit_up/data"
OUT_DIR  = os.path.join(DATA_DIR, "strategy")
os.makedirs(OUT_DIR, exist_ok=True)
PKL_PATH = os.path.join(DATA_DIR, "merge_daily_limit.parquet")
# CONCEPT_PATH = os.path.join(DATA_DIR, "同花顺概念成分股.csv")
LIVE_DATE = None
NEXT_DATE = None

BUY_COST   = 2.85e-4 + 0.003  # 佣金万2.85 + 30bp滑点
SELL_COST  = 7.85e-4 + 0.003  # 佣金+印花税万7.85 + 30bp滑点
STOP_LOSS  = -0.05
HOLD_DAYS  = 5
N_SAMPLE_TRAIN = 1_200_000
N_ROUNDS = 250
SEAL_FILTER_FRAC = 0.30
SEED = 42
POS_THR = 0.05    # (B) 标签挖模糊带: |real_ret|<=POS_THR 剔除模糊样本(过滤竞价微利)

# ===== 实盘日期（运行前修改）=====
SIGNAL_DATE = '20260730'
BUY_DATE    = '20260731'
# ================================

# ============================================================
# 1. 数据加载 + 主板过滤
# ============================================================
print("\n[1] 加载并过滤主板 ...")
t0 = time.time()
df = pd.read_parquet(PKL_PATH)   # [v40parquet] pyarrow引擎, 跨pandas版本兼容
df['ts_code']    = df['ts_code'].astype(str).str.strip()
df['trade_date'] = df['trade_date'].astype(str).str.strip()
# [截断] 数据截至 MAX_DATE
MAX_DATE = '20260731'
df = df[df['trade_date'] <= MAX_DATE].reset_index(drop=True)
print(f"    截断到 {MAX_DATE}: {len(df)} 行")
# 剔除 open-only 日(整日无收盘价, 如 0803 仅开盘价):
#   根因: open-only 日会让前一交易日涨停股 next_open 有值 → can_buy=True → 进入 dm 训练集,
#         污染 walk-forward 全部窗口 → 数据增量更新后历史预测漂移, 无法实盘跟踪。
#   修复: 剔除后, 最新信号日候选须等次日完整数据才入池; 历史窗口(expanding train)天然冻结,
#         新增完整日只增加新窗口, 不改变已决窗口的模型与预测。
_n_close = df.groupby('trade_date')['close'].apply(lambda s: s.notna().sum())
_open_only = sorted(set(_n_close[_n_close == 0].index))
if _open_only:
    df = df[~df['trade_date'].isin(_open_only)].reset_index(drop=True)
    print(f"    剔除 open-only 日 {_open_only}: {len(df)} 行")
all_dates = sorted(df['trade_date'].unique())
date_to_idx = {d: i for i, d in enumerate(all_dates)}
n_dates = len(all_dates)
name_map = df.drop_duplicates('ts_code').set_index('ts_code')['name'].to_dict()
lookup = df.set_index(['ts_code', 'trade_date'])
def get_row(code, date):
    try: return lookup.loc[(code, date)]
    except KeyError: return None

# ============================================================
# 除权除息处理: 读分红送转数据, 卖出时还原除权跳变
# ============================================================
DIV_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '分红送转数据.csv')
div_map = {}   # (ts_code, ex_date) -> (stk_bo_rate, stk_co_rate, cash_div)
if os.path.exists(DIV_CSV):
    div_df = pd.read_csv(DIV_CSV)
    for _, r in div_df.iterrows():
        try:
            code = str(r['ts_code']).strip()
            ex = str(int(float(r['ex_date']))).strip() if pd.notna(r['ex_date']) else ''
            if not code or not ex: continue
            bo = float(r['stk_bo_rate']) if pd.notna(r['stk_bo_rate']) else 0.0
            co = float(r['stk_co_rate']) if pd.notna(r['stk_co_rate']) else 0.0
            cd = float(r['cash_div']) if pd.notna(r['cash_div']) else 0.0
            div_map[(code, ex)] = (bo, co, cd)
        except: pass
    print(f"    分红送转表加载: {len(div_map)} 条除权记录")
else:
    print(f"    [警告] 未找到分红送转表: {DIV_CSV}")

def ex_rights_adj(code, date, price):
    """若 (code, date) 当日除权, 将除权后价格还原到除权前口径:
       除权前价 = 除权后价 × (1 + 送 + 转) + 每股现金分红
       否则原样返回"""
    key = (code, date)
    if key in div_map:
        bo, co, cd = div_map[key]
        f = 1.0 + (bo or 0.0) + (co or 0.0)
        return price * f + (cd or 0.0), True
    return price, False

def jump_guard(code, date, price, prev_close=None):
    """脏数据守卫: 无除权记录但卖出价相对昨收跌幅超过跌停幅度(含容差),
       判定为异常跳空(数据错位/拆分错行), 用跌停价兜底避免假亏损.
       若 prev_close 缺失则原样返回."""
    if prev_close is None or not np.isfinite(prev_close) or prev_close <= 0:
        return price
    if (code, date) in div_map:
        return price  # 真除权已由 ex_rights_adj 处理, 不重复兜底
    _dl_real = true_limit_px(code, date, 'down')
    down_limit = _dl_real if _dl_real is not None else round(prev_close * (1 - limit_rate(code, date)), 2)
    # 允许 1% 容差(舍入误差); 低于跌停价 1% 以上视为异常
    if price < down_limit * 0.99:
        return down_limit
    return price

def sell_price_adjust(code, date, price, prev_close=None):
    """卖出价综合修正: ① 除权还原(ex_rights_adj) ② 跳空守卫(jump_guard).
       返回修正后价格与是否发生过修正"""
    price2, is_ex = ex_rights_adj(code, date, price)
    if is_ex:
        return price2, True
    price3 = jump_guard(code, date, price, prev_close)
    return price3, (price3 != price)

def is_main(c):
    if c.startswith('60'): return True
    if c.startswith(('000','001','002','003')): return True
    return False
df['is_main'] = df['ts_code'].apply(is_main)   # 标记可交易主板, 不删除双创/北交数据
df['is_st'] = df['name'].astype(str).str.contains('ST', case=False, na=False)   # [当日ST] ST状态按信号日判定(无未来函数)
ST_CODES = set(df.loc[df['is_st'], 'ts_code'])   # 兜底名单(limit_rate 无 date 参数时用)
_st_dates_by_code = df.loc[df['is_st'], ['ts_code','trade_date']].groupby('ts_code')['trade_date'].apply(set).to_dict()   # [ST当日化] 仅存ST股票的ST日期集合(内存极小)
print(f"    全部行 {df.shape}, 主板行 {int(df['is_main'].sum())}, 主板股票 {df.loc[df['is_main'],'ts_code'].nunique()}, 全市场股票 {df['ts_code'].nunique()}, 耗时 {time.time()-t0:.1f}s")
print(f"    pkl 日期范围 {all_dates[0]}~{all_dates[-1]} ({n_dates} 交易日)")

def _base_rate(c):
    if c.startswith(('688','300','301','302')): return 0.20
    if c.startswith(('8','4','92')): return 0.30
    return 0.10
def limit_rate(code, date=None):
    if date is not None:
        _s = _st_dates_by_code.get(code)
        if _s is not None and date in _s: return 0.05
    elif code in ST_CODES:
        return 0.05
    return _base_rate(code)

def true_limit_px(code, date, kind):
    """真实涨跌停价 (kind='up'/'down'): 直接读 up_limit/down_limit 列, 缺失返回 None"""
    r = get_row(code, date)
    if r is not None:
        col = 'up_limit' if kind == 'up' else 'down_limit'
        v = r[col]
        if v is not None and np.isfinite(float(v)) and float(v) > 0:
            return float(v)
    return None

# ============================================================
# 2. 特征工程
# ============================================================
print("\n[2] 特征工程（全市场计算，后筛选主板涨停池）...")
dm_full = df.sort_values(['ts_code','trade_date']).reset_index(drop=True)   # 全市场(含双创/北交)
dm_full['rate'] = dm_full['ts_code'].map(_base_rate)
dm_full.loc[dm_full['is_st'], 'rate'] = 0.05   # [当日ST] 当日ST涨跌幅5%(无未来函数)
g = dm_full.groupby('ts_code', sort=False)
dm_full['prev_close']   = g['close'].shift(1)
dm_full['next_open']    = g['open'].shift(-1)
dm_full['next_limit']   = g['limit'].shift(-1)
for c in ['open','high','low','close','pct_chg','turnover_rate_f','circ_mv',
          'fd_amount','open_times','first_time','last_time','limit_times',
          'volume_ratio','pre_close']:
    dm_full[c] = pd.to_numeric(dm_full[c], errors='coerce')
dm_full['pct_chg']      = dm_full['pct_chg'].fillna(0)
dm_full['amplitude']    = (dm_full['high'] - dm_full['low']) / dm_full['prev_close']
dm_full['upper_shadow'] = (dm_full['high'] - dm_full[['open','close']].max(axis=1)) / dm_full['prev_close']
dm_full['lower_shadow'] = (dm_full[['open','close']].min(axis=1) - dm_full['low']) / dm_full['prev_close']
dm_full['body']         = (dm_full['close'] - dm_full['open']).abs() / dm_full['prev_close']
dm_full['gap_up']       = (dm_full['open'] - dm_full['prev_close']) / dm_full['prev_close']
dm_full['close_pos']    = (dm_full['close'] - dm_full['low']) / ((dm_full['high'] - dm_full['low']) + 1e-9)
dm_full['turnover_rate_f'] = dm_full['turnover_rate_f'].fillna(dm_full.groupby('trade_date')['turnover_rate_f'].transform('median')).fillna(0.0)   # 当日中位数填充(无未来函数)
cm = dm_full['circ_mv'].fillna(dm_full.groupby('trade_date')['circ_mv'].transform('median')).fillna(0.0).clip(lower=1e-2)   # 当日中位数填充(无未来函数)
dm_full['log_circ_mv']  = np.log1p(cm)
dm_full['log_turnover'] = np.log1p(dm_full['turnover_rate_f'].clip(lower=0))
dm_full['is_limit_up']  = (dm_full['limit'] == 'U').astype(int)
dm_full['limit_times']  = dm_full['limit_times'].fillna(0)
dm_full['ret_5']  = dm_full['close'] / g['close'].shift(5)  - 1
dm_full['ret_10'] = dm_full['close'] / g['close'].shift(10) - 1
dm_full['ret_20'] = dm_full['close'] / g['close'].shift(20) - 1
roll_t = g['turnover_rate_f'].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
roll_h = g['high'].rolling(20, min_periods=5).max().reset_index(level=0, drop=True)
dm_full['vol_surge']    = dm_full['turnover_rate_f'] / roll_t
dm_full['dist_20_high'] = dm_full['close'] / roll_h - 1
dm_full['fd_amount']    = dm_full['fd_amount'].fillna(0)
dm_full['open_times']   = dm_full['open_times'].fillna(0)
dm_full['log_fd_amount']= np.log1p(dm_full['fd_amount'].clip(lower=0) / 1e8)
dm_full['seal_strength']= dm_full['fd_amount'] / (cm * 1e4 + 1)
dm_full['small_cap']    = (dm_full['log_circ_mv'] < 12.0).astype(int)   # 固定阈值
dm_full['high_turnover']= (dm_full['turnover_rate_f'] > 10).astype(int)
# [v35 新增] volume_ratio 直接作为特征
dm_full['volume_ratio'] = dm_full['volume_ratio'].fillna(1.0)
# [v35 新增] gap_from_pre: 用前复权收盘价算开盘缺口(与gap_up互补)
dm_full['gap_from_pre'] = (dm_full['open'] - dm_full['pre_close']) / dm_full['pre_close'].clip(lower=1e-4)
dm_full['gap_from_pre'] = dm_full['gap_from_pre'].replace([np.inf, -np.inf], 0).fillna(0)
# [v35 新增] up_stat: "n/m" → 连板密度 n_board_ratio = n/m
def parse_up_stat(s):
    if pd.isna(s) or not isinstance(s, str): return np.nan
    s_clean = s.strip().strip("'")
    if '/' not in s_clean: return np.nan
    try:
        parts = s_clean.split('/')
        n, m = int(parts[0]), int(parts[1])
        return n / m if m > 0 else np.nan
    except: return np.nan
dm_full['n_board_ratio'] = dm_full['up_stat'].map(parse_up_stat)
dm_full['n_board_ratio'] = dm_full['n_board_ratio'].fillna(dm_full.groupby('trade_date')['n_board_ratio'].transform('median')).fillna(0.0)   # 当日中位数填充(无未来函数)
def parse_hms(s):
    """将 hhmmss 转为距 9:25 的秒数(含集合竞价起点), 扣除 11:30-13:00 午休 90min"""
    if not np.isfinite(s): return np.nan
    s = int(s); h = s // 10000; m = (s % 10000) // 100; sec = s % 100
    if h < 9 or h > 15 or (h == 9 and m < 25): return np.nan
    v = (h - 9) * 3600 + m * 60 + sec - 1500  # 减去9:25偏移
    if v > 7200: v -= 5400  # 11:30后扣除午休 90min
    return max(0.0, min(v, 14700.0))
dm_full['first_seal_sec'] = dm_full['first_time'].map(parse_hms)
dm_full['last_seal_sec']  = dm_full['last_time'].map(parse_hms)
dm_full['first_seal_sec'] = dm_full['first_seal_sec'].fillna(dm_full.groupby('trade_date')['first_seal_sec'].transform('median')).fillna(0.0)   # 当日中位数填充(无未来函数)
dm_full['last_seal_sec']  = dm_full['last_seal_sec'].fillna(dm_full.groupby('trade_date')['last_seal_sec'].transform('median')).fillna(0.0)   # 当日中位数填充(无未来函数)

# (E) 封板质量动态特征 (信号日N口径, 无未来函数)
dm_full['is_seal_broken'] = (dm_full['open_times'] > 0).astype(int)
dm_full['seal_span']      = (dm_full['last_seal_sec'] - dm_full['first_seal_sec']).clip(lower=0)
_cmv = dm_full['circ_mv'].fillna(dm_full.groupby('trade_date')['circ_mv'].transform('median')).fillna(0.0).clip(lower=1e-2)   # 当日中位数填充(无未来函数)
dm_full['seal_ratio']     = dm_full['fd_amount'].clip(lower=0) / (_cmv * 1e4 * dm_full['turnover_rate_f'].clip(lower=1e-4) + 1)

# [20260814] 龙虎榜特征(top_list, N日15:00后出, N+1 09:25前已知 -> 无未来函数; 稀疏填0)
#   is_top       = 是否上榜 0/1(游资/机构进场标记)
#   top_net_ratio= 龙虎榜净买额/流通市值(net_amount万元/circ_mv万元 -> 无量纲)
for _c in ['net_amount','l_buy','l_sell']:
    if _c not in dm_full.columns:
        dm_full[_c] = 0.0
    dm_full[_c] = pd.to_numeric(dm_full[_c], errors='coerce').fillna(0.0)
_cmv_top = dm_full['circ_mv'].fillna(dm_full.groupby('trade_date')['circ_mv'].transform('median')).fillna(0.0).clip(lower=1e-2)   # 万元
dm_full['is_top'] = (dm_full['net_amount'] != 0).astype(int)
dm_full['top_net_ratio'] = dm_full['net_amount'] / (_cmv_top + 1)   # 净买(万元)/流通市值(万元)
# [20260814] 龙虎榜席位特征(top_inst, 每股票日聚合买1-5/卖1-5, 无未来函数; 稀疏填0)
for _c in ['top_inst_net','top_inst_buy','top_inst_sell','top_inst_inst_net','top_inst_hgt_net','top_inst_n_buyer']:
    if _c not in dm_full.columns:
        dm_full[_c] = 0.0
    dm_full[_c] = pd.to_numeric(dm_full[_c], errors='coerce').fillna(0.0)
_cmv_inst = dm_full['circ_mv'].fillna(dm_full.groupby('trade_date')['circ_mv'].transform('median')).fillna(0.0).clip(lower=1e-2)   # 万元
dm_full['inst_net_ratio']  = dm_full['top_inst_inst_net'] / (_cmv_inst + 1)   # 机构净买/流通市值
dm_full['hgt_net_ratio']   = dm_full['top_inst_hgt_net'] / (_cmv_inst + 1)    # 北向净买/流通市值
dm_full['inst_n_buyer']    = dm_full['top_inst_n_buyer'].astype(int)
# [20260815] 资金流特征(moneyflow, N日15:00后出, N+1 09:25前已知 -> 无未来函数)
for _c in ['net_mf_amount','buy_elg_amount','sell_elg_amount','amount']:
    if _c not in dm_full.columns:
        dm_full[_c] = 0.0
    dm_full[_c] = pd.to_numeric(dm_full[_c], errors='coerce').fillna(0.0)
_cmv_mf = dm_full['circ_mv'].fillna(dm_full.groupby('trade_date')['circ_mv'].transform('median')).fillna(0.0).clip(lower=1e-2)
dm_full['mf_net_ratio'] = dm_full['net_mf_amount'] / (_cmv_mf * 1e4 + 1)   # 净流入(万元)/流通市值(元)
_amt_mf = dm_full['amount'].clip(lower=1e-2)
dm_full['mf_elg_ratio'] = (dm_full['buy_elg_amount'] - dm_full['sell_elg_amount']) / (_amt_mf * 10 + 1)   # 超大单净额(万元)/成交额(千元*10->万元)
print(f"    资金流特征: mf_net_ratio 非零 {((dm_full['mf_net_ratio']!=0).mean()):.1%}, mf_elg_ratio 非零 {((dm_full['mf_elg_ratio']!=0).mean()):.1%}")          # 买方席位路数
print(f"    席位特征: 机构净买非零 {(dm_full['top_inst_inst_net']!=0).mean():.1%}, 北向非零 {(dm_full['top_inst_hgt_net']!=0).mean():.1%}, 有买方席位 {(dm_full['top_inst_n_buyer']>0).mean():.1%}")   # 净买(万元)/流通市值(万元)
print(f"    龙虎榜特征: is_top 上榜占比 {(dm_full['is_top']==1).mean():.1%}, top_net_ratio 非零 {(dm_full['top_net_ratio']!=0).mean():.1%}")

dm_full['up_limit_next'] = dm_full.groupby('ts_code')['up_limit'].shift(-1)   # T日行存T+1真实涨停价(9:25已知, 无未来函数)
dm = dm_full[(dm_full['limit'] == 'U') & dm_full['is_main']].reset_index(drop=True).copy()   # 可交易池=主板涨停
# ---- ST 过滤（信号日 N 口径，无未来函数）----
dm['lup_sig']  = dm['up_limit_next']   # 次日真实涨停价(N+1涨跌停价已提前获得, 与next_open同日展示)
n_lu = len(dm)
dm = dm[~dm['is_st']].reset_index(drop=True)   # [当日ST] 信号日当日非ST才保留(无未来函数)
print(f"    涨停池(信号日 limit=='U'): {n_lu} 行 | 剔除 ST {n_lu-len(dm)} -> {len(dm)} 行")

# ============================================================
# 2.5 开盘价派生特征（N+1 日开盘价 next_open, 9:25 集合竞价已定；不使用集合竞价 *_auc，不截断样本）
# ============================================================
print("\n[2.5] 直接用开盘价(next_open, N+1日9:25已知)派生特征 (不截断样本, 覆盖全量窗口) ...")
# N+1 涨停价由 N 收盘推算(9:25 已知)；开盘价两项特征均为 9:25 可得信息
dm['lup_next']        = dm['up_limit_next']   # 次日真实涨停价
dm['open_gap_N1']     = (dm['next_open'] - dm['close']) / dm['close']
dm['open_to_limit_N1']= (dm['lup_next'] - dm['next_open']) / dm['lup_next']
print(f"    开盘价特征(不截断): {len(dm)} 行, 全量窗口")

FEATURES_BASE = ['pct_chg','amplitude','lower_shadow','body','gap_up','close_pos',
            'log_turnover','log_circ_mv','ret_5','ret_10','vol_surge','dist_20_high',
            'seal_strength','limit_times',
            'first_seal_sec',
            'volume_ratio','gap_from_pre','n_board_ratio']
# (C) 已删除冗余 FEATURES_AUCTION (auc_turn_N1 等5个竞价特征无数据源, 属死代码)

# (D) 梯队位置/龙头唯一性特征: 基于当日非ST涨停池连板高度分布 (信号日N口径, 无未来函数)
lu_mask = dm_full['limit'] == 'U'
lu_df = dm_full[lu_mask & ~dm_full['is_st']]   # [当日ST] 当日非ST涨停池(无未来函数)
ladder_stats = {d: g['limit_times'].values.astype(float) for d, g in lu_df.groupby('trade_date')}
def add_ladder_features(frame):
    def _f(row):
        d = row['trade_date']; lt = row['limit_times']
        if d not in ladder_stats:
            return pd.Series({'n_same_height':1,'height_rank':0.5})
        allt = ladder_stats[d]; same = int((allt==lt).sum()); higher = int((allt>lt).sum()); tot = len(allt)
        return pd.Series({'n_same_height':same,
                          'height_rank': (higher/tot) if tot else 0.5})
    return pd.concat([frame, frame.apply(_f, axis=1)], axis=1)
dm = add_ladder_features(dm)
# (G) 交互项: 连板高度 × 当日市场连板广度 (信号日N口径, 无未来函数)
_nzt = dm_full[dm_full['limit']=='U'].groupby('trade_date')['ts_code'].size()
dm['n_zt_today'] = dm['trade_date'].map(_nzt).fillna(0.0)   # 固定常数
dm['ht_x_nzt']   = dm['limit_times'] * dm['n_zt_today']
FEATURES_OPEN    = ['open_gap_N1','open_to_limit_N1']
FEATURES_LADDER  = ['n_same_height','height_rank']
FEATURES_SEAL    = ['is_seal_broken','seal_span','seal_ratio']
FEATURES_INTERACT= ['ht_x_nzt']                                                 # (G) 交互项: 连板高度×市场广度
FEATURES_TOP    = ['is_top','top_net_ratio']                                      # (20260814) 龙虎榜: 是否上榜/净买强度
FEATURES_INST   = ['inst_net_ratio','hgt_net_ratio','inst_n_buyer']                   # (20260814) 席位: 机构净买/北向净买/买方路数
FEATURES_FLOW   = ['mf_net_ratio','mf_elg_ratio']                                 # (20260815) 资金流: 主力净流入/超大单占比
FEAT_A = FEATURES_BASE
FEAT_B = FEATURES_BASE + FEATURES_OPEN + FEATURES_LADDER + FEATURES_SEAL + FEATURES_INTERACT + FEATURES_TOP + FEATURES_INST + FEATURES_FLOW
print(f"    特征数: 基线A {len(FEAT_A)} | B(全量) {len(FEAT_B)}  [BASE{len(FEATURES_BASE)}+OPEN{len(FEATURES_OPEN)}+LADDER{len(FEATURES_LADDER)}+SEAL{len(FEATURES_SEAL)}+INTERACT{len(FEATURES_INTERACT)}+TOP{len(FEATURES_TOP)}+INST{len(FEATURES_INST)}+FLOW{len(FEATURES_FLOW)}]")

# ============================================================
# 3. 标签
# ============================================================
print("\n[3] 构建标签（涨停池，scan_label 逐行）...")
lup_next = dm['lup_next']   # 次日真实涨停价
can_buy = (dm['next_open'] < lup_next) & (dm['next_limit'] != 'D') \
          & dm['next_open'].notna() & (dm['next_open'] > 0)
def scan_label(code, N_date):
    j = date_to_idx.get(N_date)
    if j is None or j + 2 >= n_dates: return np.nan
    brow = get_row(code, all_dates[j + 1])
    if brow is None: return np.nan
    open_p = float(brow['open'])
    if not np.isfinite(open_p) or open_p <= 0: return np.nan
    buy_price = open_p
    # [v35修正] 买入日(j+1)断板(非跌停) → 与回测引擎 force_open_sell 一致: 次日开盘卖
    #   - 正常开盘: 开盘价卖
    #   - 开盘=跌停但盘中打开: 跌停价卖
    #   - 开盘=跌停全日封死: 挂单等次日再试
    buy_row = get_row(code, all_dates[j + 1])
    buy_limit = buy_row['limit'] if buy_row is not None else 'U'
    if buy_limit != 'U' and buy_limit != 'D':
        # 买入日断板 → 扫描次日开盘卖 (force_open_sell 镜像)
        for k in range(j + 2, n_dates):   # 去掉HOLD_DAYS上限
            t = get_row(code, all_dates[k])
            if t is None: continue
            if not np.isfinite(float(t['open'])) or float(t['open']) <= 0: continue  # 停牌挂单
            sp2 = float(t['open'])
            _dl_real = true_limit_px(code, all_dates[k], 'down')
            if _dl_real is not None:
                down_limit = _dl_real
            else:
                dl_rate = limit_rate(code, all_dates[k])
                prev_r = get_row(code, all_dates[k - 1])
                prev_close = float(prev_r['close']) if prev_r is not None else buy_price
                down_limit = round(prev_close * (1 - dl_rate), 2)
            at_down = abs(sp2 - down_limit) < 0.005   # 开盘=真实跌停价(0.005元容差), 无需比例容差
            if at_down:
                high2 = float(t['high']) if np.isfinite(float(t['high'])) else sp2
                if high2 > down_limit * 1.005:
                    # 盘中打开跌停 → 跌停价卖
                    return (down_limit - buy_price) / buy_price - BUY_COST - SELL_COST
                # else: 全日跌停封死 → 保持挂单, 下一天再试
            else:
                # 正常开盘 → 开盘价卖
                return (sp2 - buy_price) / buy_price - BUY_COST - SELL_COST
        # 一直跌停封死卖不出 → 末日收盘价兜底
        last_k2 = n_dates - 1   # 去掉HOLD_DAYS
        lr2 = get_row(code, all_dates[last_k2])
        sell2 = float(lr2['close']) if (lr2 is not None and np.isfinite(float(lr2['close'])) and float(lr2['close']) > 0) else buy_price
        return (sell2 - buy_price) / buy_price - BUY_COST - SELL_COST
    # V31/V32: 断板/止损 当日收盘价卖出 (与回测引擎执行一致)
    # [T+1 守卫] 最早卖出日 = k 起始 j+2 = 买入日(j+1)的次日 -> 持仓>=1天, 严格满足 T+1。
    #   买入日当天(j+1)绝不进入卖出扫描, 不会出现"当日买、当日收盘卖"的违规。
    assert (j + 2) - (j + 1) >= 1, "[T+1] 标签最早卖日须晚于买入日至少1天"
    for k in range(j + 2, n_dates):   # 去掉HOLD_DAYS上限: 连板无限持有到断板/数据末尾
        t = get_row(code, all_dates[k])
        if t is None: continue
        cl = t['close']
        if cl is None or not np.isfinite(float(cl)): continue
        close_k = float(cl)
        ret_est = (close_k - buy_price) / buy_price - BUY_COST - SELL_COST
        if t['limit'] != 'U' or ret_est <= STOP_LOSS:
            # 一字跌停卖不出(与回测引擎对称): 开盘=跌停时无法按收盘价卖
            #   - 最高≠跌停(盘中打开): 按跌停价卖
            #   - 最高=跌停(全日封死): 继续持有, 下一天重新判断
            _opk = float(t['open']) if np.isfinite(float(t['open'])) else None
            _dlr2 = limit_rate(code, all_dates[k])
            _prv = get_row(code, all_dates[k-1])
            _pc2 = float(_prv['close']) if _prv is not None else buy_price
            _dl2 = round(_pc2 * (1 - _dlr2), 2)
            if _opk is not None and _opk > 0 and abs(_opk - _dl2)/max(_opk, 0.01) < 0.005:
                _hi2 = float(t['high']) if np.isfinite(float(t['high'])) else _opk
                if _hi2 > _dl2 * 1.005:
                    # 盘中打开跌停 → 按跌停价卖
                    return (_dl2 - buy_price) / buy_price - BUY_COST - SELL_COST
                # else: 全日封死 → continue, 下一天重新判断
                continue
            # 正常断板 → 当日收盘价卖出
            return (close_k - buy_price) / buy_price - BUY_COST - SELL_COST
    # 一直涨停到数据末尾 => 末日收盘价兜底
    last_k = n_dates - 1   # 去掉HOLD_DAYS
    lr = get_row(code, all_dates[last_k])
    sell = float(lr['close']) if (lr is not None and np.isfinite(float(lr['close'])) and float(lr['close']) > 0) else buy_price
    return (sell - buy_price) / buy_price - BUY_COST - SELL_COST
u_vals = dm.apply(lambda r: scan_label(r['ts_code'], r['trade_date']), axis=1)
dm['real_ret'] = u_vals.values
dm['can_buy']  = can_buy.values
dm = dm[np.isfinite(dm['real_ret']) & dm['can_buy']].reset_index(drop=True)
# [20260811修复] 候选池(回测测试集/实盘候选)不挖模糊带 —— 挖模糊带是训练集清洗, 用于测试集=未来函数
#   (0716案例: 回测候选22只(挖模糊带) vs 实盘候选37只(不挖) 口径不一致; 实盘9:25不知未来real_ret)
#   dm_cand = 特征齐全的全部候选(含 |ret|<=POS_THR 模糊带, 与实盘 else 分支同口径)
#   dm_train = dm_cand 挖模糊带后的子集(仅训练用, 清洗标签噪声)
dm = dm.replace([np.inf, -np.inf], np.nan)
dm_cand = dm.dropna(subset=FEAT_B + ['real_ret']).reset_index(drop=True)
n_pre = len(dm_cand)
dm_train = dm_cand[dm_cand['real_ret'].abs() > POS_THR].reset_index(drop=True)
print(f"    候选池(不挖模糊带): {n_pre} | 训练集(挖模糊带): {len(dm_train)} (剔除|ret|<={POS_THR:.0%}模糊样本 {n_pre-len(dm_train)})")
dm = dm_train.copy()   # 后续 dm 引用 = 训练集(排序/dmin/dmax/train_df)

def hand_auc(y, p):
    p = np.asarray(p, float); y = np.asarray(y, int)
    mask = np.isfinite(p); p = p[mask]; y = y[mask]
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p)+1)
    n_pos = y.sum(); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0: return float('nan')
    return (ranks[y==1].sum() - n_pos*(n_pos+1)/2) / (n_pos*n_neg)

def eval_precision(test_df, ks=(0.05,0.10,0.20)):
    """(H) 实盘导向评估: Top-K 精度 + 分层单调性(头部3档均值 - 尾部3档均值)"""
    d = test_df[['pred_ret','real_ret']].dropna()
    if len(d) < 20:
        return {'prec@5':float('nan'),'prec@10':float('nan'),'prec@20':float('nan'),'spread':float('nan')}
    order = np.argsort(-d['pred_ret'].values)
    y = (d['real_ret'].values > POS_THR).astype(int)
    out = {}
    for k in ks:
        n = max(1, int(len(d)*k))
        out[f'prec@{int(k*100)}'] = float(y[order[:n]].mean())
    dec = pd.qcut(d['pred_ret'].rank(method='first'), 10, labels=False)
    dm_dec = d.groupby(dec)['real_ret'].mean()
    out['spread'] = float(dm_dec.iloc[-3:].mean() - dm_dec.iloc[:3].mean())
    return out

ybin = (dm['real_ret'] > 0).astype(int).values

# ============================================================
# 4. 定义 Walk-forward 滚动窗口 (expanding train + 1个月 test, 每月训练一次)
# ============================================================
print("\n[4] 定义 Walk-forward 滚动窗口 (expanding train + 1个月 test, 每月训练一次) ...")
np.random.seed(SEED); random.seed(SEED)   # 固定全局种子, 保证可复现
# [v35修复·20260803] 单键 sort_values('trade_date') quicksort 不稳定 + 受整体数组影响:
#   数据尾部变化 → 同日涨停股行序打乱 → XGBoost subsample 按行采样 → 全部窗口模型漂移。
#   改双键稳定排序 (trade_date, ts_code), 行序与数据尾部无关 → 历史窗口冻结。
dm = dm.sort_values(['trade_date','ts_code']).reset_index(drop=True)
dm['td'] = pd.to_datetime(dm['trade_date'])
dm_cand['td'] = pd.to_datetime(dm_cand['trade_date'])   # [20260811] 候选池同加 td(walk-forward 测试集过滤用)
dmin = dm['td'].min(); dmax = dm['td'].max()
WINDOWS = []
cur = dmin + pd.DateOffset(months=6)     # 首窗 test 起点: 训练含 6 个月历史
while True:
    te = cur + pd.DateOffset(months=1) - pd.Timedelta(days=1)   # [20260811] 每月训练一次
    if te > dmax: te = dmax
    if cur > dmax: break
    WINDOWS.append((cur, te))
    if te >= dmax: break
    cur = cur + pd.DateOffset(months=1)   # [20260811] 每月训练一次
print(f"    训练起点固定 {dmin.date()} | 共 {len(WINDOWS)} 个滚动窗口")
for i,(s,e) in enumerate(WINDOWS):
    print(f"      W{i+1}: train<= {s.date()} | test {s.date()}~{e.date()}")

# (J) 超参微调: 打板高噪声数据, max_depth 6->4 + 正则, 抑制过拟合
params_reg = {'objective':'reg:squarederror','eval_metric':'rmse','eta':0.05,
              'max_depth':4,'min_child_weight':3,'subsample':0.7,'colsample_bytree':0.7,
              'reg_lambda':1.5,'reg_alpha':0.5,'seed':SEED,'nthread':1}   # 单线程=完全确定性(多线程浮点累加非确定)
params_bin = {'objective':'binary:logistic','eval_metric':'auc','eta':0.05,
              'max_depth':4,'min_child_weight':3,'subsample':0.7,'colsample_bytree':0.7,
              'reg_lambda':1.5,'reg_alpha':0.5,'seed':SEED,'nthread':1}   # 单线程=完全确定性(多线程浮点累加非确定)

def train_models_df(tr_df, feats):
    """在给定训练集上训练 reg+binary 模型; (K) 时间加权: 近期样本权重高"""
    if len(tr_df) > N_SAMPLE_TRAIN:
        tr_df = tr_df.sample(N_SAMPLE_TRAIN, random_state=SEED).reset_index(drop=True)
    yr = tr_df['real_ret'].values
    yb = (yr > 0).astype(int)
    spw = (yb == 0).sum() / max((yb == 1).sum(), 1)
    # (K) 时间加权: w 从 0.2(最早) 线性增至 1.0(最新), 应对打板风格漂移
    t0 = tr_df['td'].min(); t1 = tr_df['td'].max(); span = max((t1 - t0).days, 1)
    w = (0.2 + 0.8 * (tr_df['td'] - t0).dt.days / span).clip(lower=0.05).values
    dtr = xgb.DMatrix(tr_df[feats].values, label=yr, weight=w)
    reg = xgb.train({**params_reg}, dtr, num_boost_round=N_ROUNDS, verbose_eval=False)
    dtb = xgb.DMatrix(tr_df[feats].values, label=yb, weight=w)
    binm = xgb.train({**params_bin, 'scale_pos_weight':spw}, dtb, num_boost_round=N_ROUNDS, verbose_eval=False)
    return reg, binm

# ============================================================
# 5. 构建买点
# ============================================================
print("\n[5] 构建买点（按 pred 列 + 封单厚度过滤）...")
def build_cand(back, pr_col, pb_col, thr, mode, seal_frac):
    d = back.copy()
    if mode == 'bin':
        d = d[d[pb_col] >= thr]
    else:
        d = d[d[pr_col] >= thr]
    def _nd(x):
        j = date_to_idx.get(x)
        return all_dates[j+1] if (j is not None and j+1 < n_dates) else None
    d['nd'] = d['trade_date'].map(_nd)
    d = d.dropna(subset=['nd'])
    cbd = {}
    for nd, grp in d.groupby('nd'):
        lst = list(zip(grp['ts_code'].values, grp[pb_col].values, grp[pr_col].values,
                       grp['trade_date'].values))
        lst.sort(key=lambda x: -x[2])
        cbd[nd] = lst
    return cbd

# ============================================================
# 6. 逐日盯市回测
# ============================================================
def run_backtest(cand_by_date, label, dates=None, pos_frac=1.0, cap_single=1.0):
    max_pos = 1
    if dates is not None:
        back_dates = dates
    else:
        if not cand_by_date:
            raise ValueError("run_backtest: 缺少 dates 且无候选")
        first_buy = min(cand_by_date.keys())
        back_dates = all_dates[date_to_idx[first_buy]:]
    date_pos = {d: i for i, d in enumerate(back_dates)}
    reserve = 1.0
    slot_alloc=[0.0]*max_pos; slot_shares=[0.0]*max_pos; slot_stock=[None]*max_pos
    slot_state=['idle']*max_pos; slot_pending=[None]*max_pos; slot_buy_price=[0.0]*max_pos
    slot_sig=[None]*max_pos; slot_buy_date=[None]*max_pos; slot_weight=[0.0]*max_pos; equity=[]; trades=[]
    for i, date in enumerate(back_dates):
        # 清理隔日锁仓(跌停开盘卖出→当日锁仓, 隔日释放)
        for k in range(max_pos):
            if slot_pending[k] == 'day_block':
                slot_state[k] = 'idle'; slot_pending[k] = None
        # [v34 T+1] 处理买入日断板→T+1不满足→次日开盘卖挂单
        # 停牌则锁仓等待复牌; 复牌后:
        #   - 正常开盘: 开盘直接卖
        #   - 开盘=跌停但曾打开: 按跌停价卖→当日锁仓(盘中卖出, 当日不可再买)
        #   - 开盘=跌停+全日封死: 保持挂单
        for k in range(max_pos):
            if slot_pending[k] == 'force_open_sell':
                brow2 = get_row(slot_stock[k], date)
                if brow2 is not None and np.isfinite(float(brow2['open'])) and float(brow2['open']) > 0:
                    sp2 = float(brow2['open'])
                    # 检查开盘是否为跌停
                    _dl_real = true_limit_px(slot_stock[k], date, 'down')
                    prev_row = get_row(slot_stock[k], back_dates[max(0,i-1)])
                    if prev_row is not None:
                        prev_close = float(prev_row['close'])
                        down_limit = _dl_real if _dl_real is not None else round(prev_close * (1 - limit_rate(slot_stock[k], date)), 2)
                        at_down = abs(sp2 - down_limit) < 0.005   # 开盘=真实跌停价(0.005元容差), 无需比例容差
                    else:
                        at_down = False
                    if at_down:
                        # 开盘=跌停, 查当日最高是否曾打开
                        high2 = float(brow2['high']) if np.isfinite(float(brow2['high'])) else sp2
                        if high2 > down_limit * 1.005:
                            # 盘中打开跌停 → 按跌停价卖, 当日锁仓
                            _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                            _pc = float(_pr["close"]) if _pr is not None else None
                            down_limit, _ex = sell_price_adjust(slot_stock[k], date, down_limit, _pc)
                            reserve += slot_shares[k] * down_limit * (1-SELL_COST)
                            ret2 = down_limit*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k] - 1
                            trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                           'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                           'sell_price':down_limit,'ret':ret2,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'t1_open_sell'})
                            slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None
                            slot_state[k]='holding'; slot_pending[k]='day_block'
                        # else: 全日跌停封死 → 保持挂单, 下一天再试
                    else:
                        # 正常开盘(非跌停) → 正常卖出
                        _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                        _pc = float(_pr["close"]) if _pr is not None else None
                        sp2, _ex = sell_price_adjust(slot_stock[k], date, sp2, _pc)
                        reserve += slot_shares[k] * sp2 * (1-SELL_COST)
                        ret2 = sp2*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k] - 1
                        trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                       'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                       'sell_price':sp2,'ret':ret2,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'t1_open_sell'})
                        slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None; slot_state[k]='idle'; slot_pending[k]=None
                # 继续停牌则保持挂单
        free=[k for k in range(max_pos) if slot_state[k]=='idle' and slot_shares[k]==0]
        if free and date in cand_by_date:
            for (code,prob,pr,sig) in cand_by_date[date]:
                if not free: break
                if any(slot_stock[k]==code for k in range(max_pos)): continue
                brow=get_row(code, date)
                if brow is None: continue
                open_p=float(brow['open']); k=free.pop(0)
                # v34 满仓单吊: alloc = 当前可用现金(净值多少投多少)
                alloc = reserve
                slot_weight[k] = 1.0  # 满仓单吊 weight=100% NAV
                reserve -= alloc
                slot_shares[k]=alloc*(1-BUY_COST)/open_p; slot_alloc[k]=alloc
                slot_stock[k]=code; slot_state[k]='holding'; slot_buy_price[k]=open_p
                slot_sig[k]=sig; slot_buy_date[k]=date
        for k in range(max_pos):
            if slot_state[k]!='holding': continue
            row=get_row(slot_stock[k], date)
            if row is None: continue
            cl=float(row['close']); close=cl if (np.isfinite(cl) and cl>0) else slot_buy_price[k]
            limit=row['limit']; hold_days=i-date_pos[slot_buy_date[k]]
            # [T+1 守卫] 买入日 hold_days=0 当日不可卖(即便断板); 仅持有>=1天(T+1满足)才可当日卖
            can_t1_sell = (hold_days >= 1)
            # V32 当日平仓: 持仓>=1天(T+1满足) 且 当日未封板(断板/未涨停) -> 当日收盘价卖出
            if can_t1_sell and limit != 'U':
                # 一字跌停卖不出: 断板日开盘=跌停时无法按收盘价卖
                #   - 最高≠跌停(盘中打开): 按跌停价卖, 当日不释放仓位(day_block 隔日释放)
                #   - 最高=跌停(全日封死): 继续持有, 下一日重新判断
                _pr0 = get_row(slot_stock[k], back_dates[max(0,i-1)])
                _pc0 = float(_pr0["close"]) if _pr0 is not None else None
                _dl = true_limit_px(slot_stock[k], date, 'down')
                if _dl is None and _pc0:
                    _dlr = limit_rate(slot_stock[k], date)
                    _dl = round(_pc0 * (1 - _dlr), 2)
                _op  = float(row['open']) if np.isfinite(float(row['open'])) else None
                if _dl and _op is not None and _op > 0 and abs(_op - _dl) < 0.005:
                    _hi = float(row['high']) if np.isfinite(float(row['high'])) else _op
                    if _hi > _dl * 1.005:
                        # 盘中打开跌停 → 按跌停价卖, 当日锁仓(不释放仓位)
                        _sellp = _dl
                        _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                        _pc = float(_pr["close"]) if _pr is not None else None
                        _sellp, _ex = sell_price_adjust(slot_stock[k], date, _sellp, _pc)
                        reserve += slot_shares[k]*_sellp*(1-SELL_COST)
                        ret=_sellp*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k]-1
                        trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                       'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                       'sell_price':_sellp,'ret':ret,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'limit_break_yz'})
                        slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None
                        slot_state[k]='holding'; slot_pending[k]='day_block'   # 当日不释放仓位(隔日释放)
                    # else: 全日封死 → 继续持有, 下一日循环重新判断
                else:
                    ret_est=(close-slot_buy_price[k])/slot_buy_price[k]-BUY_COST-SELL_COST
                    reason = 'stop_loss' if ret_est<=STOP_LOSS else 'limit_break'
                    _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                    _pc = float(_pr["close"]) if _pr is not None else None
                    close, _ex = sell_price_adjust(slot_stock[k], date, close, _pc)
                    reserve += slot_shares[k]*close*(1-SELL_COST)
                    ret=close*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k]-1
                    trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                   'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                   'sell_price':close,'ret':ret,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':reason})
                    slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None; slot_state[k]='idle'; slot_pending[k]=None
            elif not can_t1_sell and limit not in ('U','D'):
                # T+1 未满足且断板(非跌停) → 标记次日开盘卖; 跌停不标记(收盘卖已处理)
                slot_pending[k] = 'force_open_sell'
            # 去掉 HOLD_DAYS 满期强平: 连板无限持有, 断板由上方常规卖出分支(含一字跌停)处理
        eq_val=reserve
        for k in range(max_pos):
            if slot_shares[k]>0:
                r=get_row(slot_stock[k], date)
                c=float(r['close']) if (r is not None and np.isfinite(float(r['close'])) and float(r['close'])>0) else slot_buy_price[k]
                eq_val+=slot_shares[k]*c
        equity.append(eq_val)
    eq=np.array(equity); n=len(trades)
    win=(np.array([t['ret'] for t in trades])>0).mean() if n else 0
    avg=np.array([t['ret'] for t in trades]).mean() if n else 0
    wins=[t['ret'] for t in trades if t['ret']>0]; losses=[t['ret'] for t in trades if t['ret']<=0]
    pl=abs(np.mean(wins)/np.mean(losses)) if losses else float('inf')
    total_ret=eq[-1]-1.0; sd=pd.to_datetime(back_dates[0]); ed=pd.to_datetime(back_dates[-1])
    yrs=(ed-sd).days/365.25; ann=(1+total_ret)**(1/yrs)-1 if (yrs>0 and total_ret>-1) else 0
    comp=float(np.prod([1+t['ret'] for t in trades])) if n else 1.0
    comp_ann=comp**(1/yrs)-1 if (yrs>0 and comp>0) else 0
    run_max=np.maximum.accumulate(eq); dd=(eq-run_max)/run_max; max_dd=dd.min()
    final_held=[]
    for k in range(max_pos):
        if slot_shares[k]>0 and slot_state[k]!='idle':
            final_held.append((slot_stock[k],slot_buy_price[k],slot_buy_date[k],slot_sig[k],slot_pending[k]))
    return {'equity':eq,'trades':trades,'n':n,'win':win,'avg':avg,'pl':pl,'total_ret':total_ret,
            'ann':ann,'max_dd':max_dd,'comp':comp,'comp_ann':comp_ann,'back_dates':back_dates,'final_held':final_held,'label':label}

def run_backtest5(cand_by_date, label, dates=None, pos_frac=1.0, cap_single=1.0):
    max_pos=5
    if dates is not None:
        back_dates = dates
    else:
        if not cand_by_date:
            raise ValueError("run_backtest5: 缺少 dates 且无候选")
        first_buy = min(cand_by_date.keys())
        back_dates = all_dates[date_to_idx[first_buy]:]
    date_pos = {d: i for i, d in enumerate(back_dates)}
    reserve = 1.0
    slot_alloc=[0.0]*max_pos; slot_shares=[0.0]*max_pos; slot_stock=[None]*max_pos
    slot_state=['idle']*max_pos; slot_pending=[None]*max_pos; slot_buy_price=[0.0]*max_pos
    slot_sig=[None]*max_pos; slot_buy_date=[None]*max_pos; slot_weight=[0.0]*max_pos; equity=[]; trades=[]
    for i, date in enumerate(back_dates):
        # 清理隔日锁仓(跌停开盘卖出→当日锁仓, 隔日释放)
        for k in range(max_pos):
            if slot_pending[k] == 'day_block':
                slot_state[k] = 'idle'; slot_pending[k] = None
        # [v34 T+1] 处理买入日断板→T+1不满足→次日开盘卖挂单
        # 停牌则锁仓等待复牌; 复牌后:
        #   - 正常开盘: 开盘直接卖
        #   - 开盘=跌停但曾打开: 按跌停价卖→当日锁仓(盘中卖出, 当日不可再买)
        #   - 开盘=跌停+全日封死: 保持挂单
        for k in range(max_pos):
            if slot_pending[k] == 'force_open_sell':
                brow2 = get_row(slot_stock[k], date)
                if brow2 is not None and np.isfinite(float(brow2['open'])) and float(brow2['open']) > 0:
                    sp2 = float(brow2['open'])
                    # 检查开盘是否为跌停
                    _dl_real = true_limit_px(slot_stock[k], date, 'down')
                    prev_row = get_row(slot_stock[k], back_dates[max(0,i-1)])
                    if prev_row is not None:
                        prev_close = float(prev_row['close'])
                        down_limit = _dl_real if _dl_real is not None else round(prev_close * (1 - limit_rate(slot_stock[k], date)), 2)
                        at_down = abs(sp2 - down_limit) < 0.005   # 开盘=真实跌停价(0.005元容差), 无需比例容差
                    else:
                        at_down = False
                    if at_down:
                        # 开盘=跌停, 查当日最高是否曾打开
                        high2 = float(brow2['high']) if np.isfinite(float(brow2['high'])) else sp2
                        if high2 > down_limit * 1.005:
                            # 盘中打开跌停 → 按跌停价卖, 当日锁仓
                            _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                            _pc = float(_pr["close"]) if _pr is not None else None
                            down_limit, _ex = sell_price_adjust(slot_stock[k], date, down_limit, _pc)
                            reserve += slot_shares[k] * down_limit * (1-SELL_COST)
                            ret2 = down_limit*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k] - 1
                            trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                           'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                           'sell_price':down_limit,'ret':ret2,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'t1_open_sell'})
                            slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None
                            slot_state[k]='holding'; slot_pending[k]='day_block'
                        # else: 全日跌停封死 → 保持挂单, 下一天再试
                    else:
                        # 正常开盘(非跌停) → 正常卖出
                        _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                        _pc = float(_pr["close"]) if _pr is not None else None
                        sp2, _ex = sell_price_adjust(slot_stock[k], date, sp2, _pc)
                        reserve += slot_shares[k] * sp2 * (1-SELL_COST)
                        ret2 = sp2*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k] - 1
                        trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                       'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                       'sell_price':sp2,'ret':ret2,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'t1_open_sell'})
                        slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None; slot_state[k]='idle'; slot_pending[k]=None
                # 继续停牌则保持挂单
        free=[k for k in range(max_pos) if slot_state[k]=='idle' and slot_shares[k]==0]
        if free and date in cand_by_date:
            for (code,prob,pr,sig) in cand_by_date[date]:
                if not free: break
                if any(slot_stock[k]==code for k in range(max_pos)): continue
                brow=get_row(code, date)
                if brow is None: continue
                open_p=float(brow['open']); k=free.pop(0)
                # v34 等仓5只: 剩余现金均分给空余仓位(铺满: 净值多少, 每只拿对应份额)
                empty_cnt = len(free) + 1   # +1 因为 k 刚被 pop 掉
                alloc = reserve / empty_cnt if empty_cnt > 0 else 0.0
                if alloc <= 0: continue
                # weight = alloc / 买入时总 NAV（cash + 其他持仓市值）
                buy_nav = reserve
                for jj in range(max_pos):
                    if jj != k and slot_shares[jj] > 0:
                        rj = get_row(slot_stock[jj], date)
                        cj = float(rj['close']) if (rj is not None and np.isfinite(float(rj['close'])) and float(rj['close'])>0) else slot_buy_price[jj]
                        buy_nav += slot_shares[jj] * cj
                slot_weight[k] = alloc / buy_nav if buy_nav > 0 else 0.0
                reserve -= alloc
                slot_shares[k]=alloc*(1-BUY_COST)/open_p; slot_alloc[k]=alloc
                slot_stock[k]=code; slot_state[k]='holding'; slot_buy_price[k]=open_p
                slot_sig[k]=sig; slot_buy_date[k]=date
        for k in range(max_pos):
            if slot_state[k]!='holding': continue
            row=get_row(slot_stock[k], date)
            if row is None: continue
            cl=float(row['close']); close=cl if (np.isfinite(cl) and cl>0) else slot_buy_price[k]
            limit=row['limit']; hold_days=i-date_pos[slot_buy_date[k]]
            # [T+1 守卫] 买入日 hold_days=0 当日不可卖(即便断板); 仅持有>=1天(T+1满足)才可当日卖
            can_t1_sell = (hold_days >= 1)
            # V32 当日平仓: 持仓>=1天(T+1满足) 且 当日未封板(断板/未涨停) -> 当日收盘价卖出
            if can_t1_sell and limit != 'U':
                # 一字跌停卖不出: 断板日开盘=跌停时无法按收盘价卖
                #   - 最高≠跌停(盘中打开): 按跌停价卖, 当日不释放仓位(day_block 隔日释放)
                #   - 最高=跌停(全日封死): 继续持有, 下一日重新判断
                _pr0 = get_row(slot_stock[k], back_dates[max(0,i-1)])
                _pc0 = float(_pr0["close"]) if _pr0 is not None else None
                _dl = true_limit_px(slot_stock[k], date, 'down')
                if _dl is None and _pc0:
                    _dlr = limit_rate(slot_stock[k], date)
                    _dl = round(_pc0 * (1 - _dlr), 2)
                _op  = float(row['open']) if np.isfinite(float(row['open'])) else None
                if _dl and _op is not None and _op > 0 and abs(_op - _dl) < 0.005:
                    _hi = float(row['high']) if np.isfinite(float(row['high'])) else _op
                    if _hi > _dl * 1.005:
                        # 盘中打开跌停 → 按跌停价卖, 当日锁仓(不释放仓位)
                        _sellp = _dl
                        _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                        _pc = float(_pr["close"]) if _pr is not None else None
                        _sellp, _ex = sell_price_adjust(slot_stock[k], date, _sellp, _pc)
                        reserve += slot_shares[k]*_sellp*(1-SELL_COST)
                        ret=_sellp*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k]-1
                        trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                       'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                       'sell_price':_sellp,'ret':ret,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':'limit_break_yz'})
                        slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None
                        slot_state[k]='holding'; slot_pending[k]='day_block'   # 当日不释放仓位(隔日释放)
                    # else: 全日封死 → 继续持有, 下一日循环重新判断
                else:
                    ret_est=(close-slot_buy_price[k])/slot_buy_price[k]-BUY_COST-SELL_COST
                    reason = 'stop_loss' if ret_est<=STOP_LOSS else 'limit_break'
                    _pr = get_row(slot_stock[k], back_dates[max(0,i-1)])
                    _pc = float(_pr["close"]) if _pr is not None else None
                    close, _ex = sell_price_adjust(slot_stock[k], date, close, _pc)
                    reserve += slot_shares[k]*close*(1-SELL_COST)
                    ret=close*(1-SELL_COST)*(1-BUY_COST)/slot_buy_price[k]-1
                    trades.append({'ts_code':slot_stock[k],'name':name_map.get(slot_stock[k],''),'sig':slot_sig[k],
                                   'buy_date':slot_buy_date[k],'sell_date':date,'buy_price':slot_buy_price[k],
                                   'sell_price':close,'ret':ret,'alloc':slot_alloc[k],'weight':slot_weight[k],'reason':reason})
                    slot_shares[k]=0; slot_alloc[k]=0.0; slot_stock[k]=None; slot_state[k]='idle'; slot_pending[k]=None
            elif not can_t1_sell and limit not in ('U','D'):
                # T+1 未满足且断板(非跌停) → 标记次日开盘卖; 跌停不标记(收盘卖已处理)
                slot_pending[k] = 'force_open_sell'
            # 去掉 HOLD_DAYS 满期强平: 连板无限持有, 断板由上方常规卖出分支(含一字跌停)处理
        eq_val=reserve
        for k in range(max_pos):
            if slot_shares[k]>0:
                r=get_row(slot_stock[k], date)
                c=float(r['close']) if (r is not None and np.isfinite(float(r['close'])) and float(r['close'])>0) else slot_buy_price[k]
                eq_val+=slot_shares[k]*c
        equity.append(eq_val)
    eq=np.array(equity); n=len(trades)
    win=(np.array([t['ret'] for t in trades])>0).mean() if n else 0
    avg=np.array([t['ret'] for t in trades]).mean() if n else 0
    wins=[t['ret'] for t in trades if t['ret']>0]; losses=[t['ret'] for t in trades if t['ret']<=0]
    pl=abs(np.mean(wins)/np.mean(losses)) if losses else float('inf')
    total_ret=eq[-1]-1.0; sd=pd.to_datetime(back_dates[0]); ed=pd.to_datetime(back_dates[-1])
    yrs=(ed-sd).days/365.25; ann=(1+total_ret)**(1/yrs)-1 if (yrs>0 and total_ret>-1) else 0
    run_max=np.maximum.accumulate(eq); dd=(eq-run_max)/run_max; max_dd=dd.min()
    return {'equity':eq,'trades':trades,'n':n,'win':win,'avg':avg,'pl':pl,'total_ret':total_ret,
            'ann':ann,'max_dd':max_dd,'back_dates':back_dates,'label':label}

# v34: 恒全仓模式, pos_frac 恒为 {date: 1.0}
pos_frac_const = {d: 1.0 for d in all_dates}


# ============================================================
# 6. Walk-forward 滚动训练 + 回测
# ============================================================
print("\n[6] Walk-forward 滚动训练 + 回测 (等仓5只 + 满仓单吊) ...")
FEATS = FEAT_B
RES = {'dates5': [], 'eq5': [], 'dates1': [], 'eq1': [], 'prev5': 1.0, 'prev1': 1.0,
       'last_m5': None, 'last_m1': None, 'trades5': [], 'trades1': []}
feat_imp_list = []
perwin_rows = []
n_win_used = 0
for wi,(s,e) in enumerate(WINDOWS):
    s_str = s.strftime('%Y%m%d'); e_str = e.strftime('%Y%m%d')
    si = next(i for i, d in enumerate(all_dates) if d >= s_str)
    ei = next(i for i, d in enumerate(all_dates) if d >= e_str)
    wd = all_dates[si: ei + 3]   # 去掉HOLD_DAYS缓冲(连板无限持有)
    # [expanding] 训练集 = 全部历史(td < s); 20260811实验: rolling12个月大幅恶化(-97%), 恢复全历史
    train_df = dm[dm['td'] < s].copy()
    test_df  = dm_cand[(dm_cand['td'] >= s) & (dm_cand['td'] <= e)].copy()   # [20260811] 测试集=dm_cand(不挖模糊带, 与实盘同口径)
    if len(test_df) < 50:
        print(f"    W{wi+1} 测试样本 {len(test_df)} 过少, 跳过"); continue
    np.random.seed(SEED); random.seed(SEED)
    reg, binm = train_models_df(train_df, FEATS)
    imp = binm.get_score(importance_type='gain'); feat_imp_list.append(imp)
    auc_base = hand_auc((test_df['real_ret']>0).astype(int).values, binm.predict(xgb.DMatrix(test_df[FEATS].values), iteration_range=(0,N_ROUNDS)))
    test_df = test_df.copy()
    test_df['pred_ret']  = reg.predict(xgb.DMatrix(test_df[FEATS].values), iteration_range=(0,N_ROUNDS))
    test_df['pred_prob'] = binm.predict(xgb.DMatrix(test_df[FEATS].values), iteration_range=(0,N_ROUNDS))
    ev = eval_precision(test_df)
    # v35 双过滤: pred_ret>=2% + pred_prob>=0.6
    test_df = test_df[(test_df['pred_ret'] >= 0.02) & (test_df['pred_prob'] >= 0.6)].copy()
    # [20260813实验] 激进买点: 只买连板>=2(不买首板)
    test_df = test_df[test_df['limit_times'] >= 2].copy()
    cbd5 = build_cand(test_df, 'pred_ret','pred_prob', 0.02,'reg',0.0)
    m5 = run_backtest5(cbd5, f'W{wi+1}-5pos', dates=wd, pos_frac=pos_frac_const, cap_single=1.0)
    cbd1 = build_cand(test_df, 'pred_ret','pred_prob', 0.02,'reg',0.0)
    m1 = run_backtest(cbd1, f'W{wi+1}-single', dates=wd, pos_frac=pos_frac_const, cap_single=1.0)
    R = RES
    eq5 = m5['equity']; bds5 = list(m5['back_dates'])
    while bds5 and R['dates5'] and bds5[0] <= R['dates5'][-1]:
        bds5 = bds5[1:]; eq5 = eq5[1:]
    if bds5:
        cum5 = R['prev5'] * np.array(eq5); R['prev5'] = cum5[-1]
        R['dates5'].extend(bds5); R['eq5'].extend(cum5)
    eq1 = m1['equity']; bds1 = list(m1['back_dates'])
    while bds1 and R['dates1'] and bds1[0] <= R['dates1'][-1]:
        bds1 = bds1[1:]; eq1 = eq1[1:]
    if bds1:
        cum1 = R['prev1'] * np.array(eq1); R['prev1'] = cum1[-1]
        R['dates1'].extend(bds1); R['eq1'].extend(cum1)
    R['last_m5'], R['last_m1'] = m5, m1
    R['trades5'].extend(m5['trades'])
    R['trades1'].extend(m1['trades'])
    # 给当前窗口的 trades 标记窗口号(cum_portfolio 在窗口边界重置)
    for t in m5['trades']: t['window'] = wi+1
    for t in m1['trades']: t['window'] = wi+1
    perwin_rows.append({'window':f'W{wi+1}','n_test':int(len(test_df)),
        'auc':round(auc_base,4),'prec5':round(ev['prec@5'],3),'prec10':round(ev['prec@10'],3),'spread':round(ev['spread'],4),
        'n5':m5['n'],'win5':round(m5['win'],4),'net5':round(m5['total_ret']+1,4),'dd5':round(m5['max_dd'],4),
        'comp1':round(m1['comp'],4),'dd1':round(m1['max_dd'],4)})
    print(f"      W{wi+1}: AUC={auc_base:.3f} P@5={ev['prec@5']:.3f} 5只终{m5['total_ret']+1:.3f} 回撤{m5['max_dd']:.1%} | 单吊复利{m1['comp']:.3f} 回撤{m1['max_dd']:.1%}")
    n_win_used += 1
print(f"\n实际滚动窗口: {n_win_used} 个")

print("\n[6.5] v35 聚合结果 ...")
eq5 = np.array(RES['eq5'], float); eq1 = np.array(RES['eq1'], float)
run_max5 = np.maximum.accumulate(eq5); dd5_min = ((eq5 - run_max5) / run_max5).min()
d0 = pd.to_datetime(RES['dates5'][0]); d1 = pd.to_datetime(RES['dates5'][-1])
yrs = (d1-d0).days/365.25; nv5 = RES['prev5']; cagr5 = nv5**(1/yrs)-1 if yrs>0 else 0
run_max1 = np.maximum.accumulate(eq1); dd1_min = ((eq1 - run_max1) / run_max1).min(); nv1 = RES['prev1']
calmar5 = cagr5/abs(dd5_min) if dd5_min < 0 else 0.0
print(f"      5只: nv={nv5:.2f} CAGR={cagr5:.2%} DD={dd5_min:.2%} Calmar={calmar5:.2f}")
print(f"      单吊: nv={nv1:.2f} DD={dd1_min:.2%}")
print(f"      结束时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")

# --- 特征重要性 (跨窗口平均) ---
if feat_imp_list:
    feat_names_map = {f'f{i}': name for i, name in enumerate(FEATS)}
    imp_df = pd.DataFrame(feat_imp_list).fillna(0)
    avg_imp = imp_df.mean().sort_values(ascending=False)
    top_n = min(20, len(avg_imp))
    top_feats = avg_imp.head(top_n)
    top_labels = [feat_names_map.get(k, k) for k in top_feats.index]
    total_gain = avg_imp.sum()
    print(f"\n    [特征重要性] Top{top_n} (gain均值, 跨{n_win_used}窗):")
    for i, k in enumerate(top_feats.index):
        name = feat_names_map.get(k, k)
        pct = top_feats[k] / total_gain * 100
        print(f"      {i+1:2d}. {name:22s} gain={top_feats[k]:>10.0f} ({pct:5.1f}%)")
    plt.figure(figsize=(11, 6.5))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))
    plt.barh(range(top_n), top_feats.values[::-1], color=colors[::-1])
    plt.yticks(range(top_n), top_labels[::-1])
    plt.xlabel(f"平均 Gain (跨{n_win_used}窗)")
    plt.title(f"Feature Importance (XGBoost binary gain, top{top_n} / {len(FEATS)} features)")
    plt.tight_layout()
    imp_chart = os.path.join(OUT_DIR, f"feature_importance_v35_{datetime.datetime.now().strftime('%Y%m%d%H%M')}.png")
    plt.savefig(imp_chart, dpi=130)
    print(f"    [特征重要性] 图 -> {imp_chart}")
    plt.close()

# --- Chart: 2条线 (5只 + 单吊) ---
plt.figure(figsize=(13, 6.5))
if RES['dates5']:
    plt.plot([pd.to_datetime(d) for d in RES['dates5']], RES['eq5'],
             label=f"5只(终{RES['eq5'][-1]:.3f})", color='#378ADD', lw=1.5)
if RES['dates1']:
    plt.plot([pd.to_datetime(d) for d in RES['dates1']], RES['eq1'],
             label=f"单吊(终{RES['eq1'][-1]:.3f})", color='#111111', lw=0.9, ls='-.')
plt.axhline(1.0, color='gray', linewidth=0.8, linestyle='--')
plt.yscale('log')
plt.title('Walk-forward Net Value (log) - v35 等仓5只 + 满仓单吊')
plt.xlabel('Date'); plt.ylabel('Net Value (log)')
plt.legend(loc='upper left', fontsize=8); plt.grid(True, alpha=0.3, which='both')
plt.tight_layout()
chart_path = os.path.join(OUT_DIR, f'equity_curve_v35_{datetime.datetime.now().strftime("%Y%m%d%H%M")}.png')
plt.savefig(chart_path, dpi=130)
print(f"    v35 净值曲线 -> {chart_path}")
plt.close()

# --- Build equity + trades per preset/kind, write Excel with separate sheets ---
TRADE_COLS = ['window','ts_code','name','sig','buy_date','sell_date','buy_price','sell_price','ret','alloc','weight','reason']
OUT_XLSX = os.path.join(OUT_DIR, f'v35_results_{datetime.datetime.now().strftime("%Y%m%d%H%M")}.xlsx')
sheet_names = []

with pd.ExcelWriter(OUT_XLSX, engine='openpyxl') as writer:
    for kind, kk in [('5pos','5'), ('single','1')]:
            # Equity
            if RES[f'dates{kk}']:
                eq_dates = RES[f'dates{kk}']
                eq_vals = np.round(RES[f'eq{kk}'], 6)
                dfe = pd.DataFrame({'date': eq_dates, 'net_value': eq_vals})
                run_max = np.maximum.accumulate(eq_vals)
                dfe['drawdown'] = np.round((eq_vals - run_max) / run_max, 6)
                sn = f"equity_5pos" if kk=="5" else f"equity_single"
                dfe.to_excel(writer, sheet_name=sn, index=False)
                sheet_names.append(sn)
                print(f"    equity_{kk} -> {len(dfe)} 行")
                # 给 trades 用: 用最近日期的 equity 值兜底(没找到时)
                eq_dates_used = list(eq_dates)
                eq_vals_used = list(eq_vals)
            # Trades
            raw = RES.get(f'trades{kk}', [])
            if raw:
                tdf = pd.DataFrame(raw)
                cols = [c for c in TRADE_COLS if c in tdf.columns]
                tdf = tdf[cols].copy()
                # buy_gap: 买入价相对昨收的涨跌幅（开盘买入，反映高开/低开幅度）
                def _bg(r):
                    try:
                        key = (r['ts_code'], r['buy_date'])
                        if key in lookup.index:
                            pc = float(lookup.loc[key, 'pre_close'])
                            return round(r['buy_price'] / pc - 1, 4) if pc > 0 else 0.0
                    except: pass
                    return 0.0
                tdf['buy_gap'] = tdf.apply(_bg, axis=1)
                # hold_days: 持仓全天数量（买入日计1天, open卖不计卖日, close卖计卖日）
                bi = tdf['buy_date'].map(date_to_idx)
                si = tdf['sell_date'].map(date_to_idx)
                os_adj = (tdf['reason'] != 't1_open_sell').astype(int)  # close卖=+1天
                tdf['hold_days'] = (si - bi) + os_adj
                # cum_portfolio 直接取 equity 曲线在该 sell_date 的值 = 当时总账户净值
                sell_dates = list(tdf['sell_date'])
                eq_map = dict(zip(eq_dates_used, eq_vals_used))
                cpl = [round(float(eq_map.get(sd, 0.0)), 6) for sd in sell_dates]
                tdf['cum_portfolio'] = cpl
                sn = f"trades_5pos" if kk=="5" else f"trades_single"
                tdf.to_excel(writer, sheet_name=sn, index=False)
                sheet_names.append(sn)
                print(f"    trades_{kk} -> {len(tdf)} 笔")
    # 逐窗明细
    if perwin_rows:
        pd.DataFrame(perwin_rows).to_excel(writer, sheet_name='walkforward_detail', index=False)
        sheet_names.append('walkforward_detail')
        print(f"    daily_detail -> {len(perwin_rows)} 行")
    # 统计指标 sheet
    if RES['dates5'] or RES['dates1']:
        def _stats(dates, eq):
            eq_a = np.array(eq, float)
            d0, d1 = pd.to_datetime(dates[0]), pd.to_datetime(dates[-1])
            yrs = (d1-d0).days/365.25
            cagr = eq_a[-1]**(1/yrs)-1 if yrs>0 else 0.0
            dr = np.diff(np.log(eq_a))
            vol = np.std(dr, ddof=1)*np.sqrt(252)
            sr = (cagr-0.03)/vol if vol>0 else 0.0
            rm = np.maximum.accumulate(eq_a)
            mdd = ((eq_a-rm)/rm).min()
            cm = cagr/abs(mdd) if mdd<0 else 0.0
            return cagr, sr, mdd, cm
        stats_rows = []
        for lbl, ds, eq in [('5pos', RES['dates5'], RES['eq5']),
                             ('single', RES['dates1'], RES['eq1'])]:
            if not ds: continue
            s = _stats(ds, eq)
            stats_rows.append({'mode': lbl,
                'period': f'{ds[0]}~{ds[-1]}',
                'final_nav': round(float(eq[-1]), 2),
                'cagr': round(s[0], 4),
                'sharpe': round(s[1], 2),
                'max_dd': round(s[2], 4),
                'calmar': round(s[3], 2)})
        pd.DataFrame(stats_rows).to_excel(writer, sheet_name='stats', index=False)
        sheet_names.append('stats')

print(f"    Excel -> {OUT_XLSX}")
eq_count = sum(1 for s in sheet_names if s.startswith('equity'))
tr_count = sum(1 for s in sheet_names if s.startswith('trades'))
print(f"    {eq_count} equity sheets + {tr_count} trades sheets + detail + stats")

# ============================================================
# 9. 统计指标打印
# ============================================================
def _stat_print(dates, eq):
    if not dates: return (0,0,0,0,'')
    a = np.array(eq, float); d0,d1=pd.to_datetime(dates[0]),pd.to_datetime(dates[-1])
    y=(d1-d0).days/365.25; c=a[-1]**(1/y)-1 if y>0 else 0
    v=np.std(np.diff(np.log(a)),ddof=1)*np.sqrt(252)
    s=(c-0.03)/v if v>0 else 0; m=((a-np.maximum.accumulate(a))/np.maximum.accumulate(a)).min()
    return c,s,m,c/abs(m) if m<0 else 0,f'{dates[0]}~{dates[-1]}'
s5=_stat_print(RES['dates5'],RES['eq5']); s1=_stat_print(RES['dates1'],RES['eq1'])
print("\n" + "="*70)
print("v35 全仓双模式: 等仓5只 + 满仓单吊")
print(f"5只回测={s5[4]}  单吊回测={s1[4]}")
print("="*70)
print(f"{'指标':30s} {'5只':>12s} {'单吊':>12s}")
print(f"{'-'*30} {'-'*12} {'-'*12}")
print(f"{'终值(倍数)':30s} {RES['prev5']:>12.2f} {RES['prev1']:>12.2f}")
print(f"{'年化收益(CAGR)':30s} {s5[0]:>12.2%} {s1[0]:>12.2%}")
print(f"{'夏普比率(Sharpe)':30s} {s5[1]:>12.2f} {s1[1]:>12.2f}")
print(f"{'最大回撤(MDD)':30s} {s5[2]:>12.2%} {s1[2]:>12.2%}")
print(f"{'Calmar比率':30s} {s5[3]:>12.2f} {s1[3]:>12.2f}")
cmp_text = f"""{'='*70}
v35 全仓双模式: 等仓5只 + 满仓单吊
5只回测={s5[4]}  单吊回测={s1[4]}
{'='*70}
{'指标':30s} {'5只':>12s} {'单吊':>12s}
{'-'*30} {'-'*12} {'-'*12}
{'终值(倍数)':30s} {RES['prev5']:>12.2f} {RES['prev1']:>12.2f}
{'年化收益(CAGR)':30s} {s5[0]:>12.2%} {s1[0]:>12.2%}
{'夏普比率(Sharpe)':30s} {s5[1]:>12.2f} {s1[1]:>12.2f}
{'最大回撤(MDD)':30s} {s5[2]:>12.2%} {s1[2]:>12.2%}
{'Calmar比率':30s} {s5[3]:>12.2f} {s1[3]:>12.2f}"""
with open(os.path.join(OUT_DIR, f'v35_summary_{datetime.datetime.now().strftime("%Y%m%d%H%M")}.txt'), 'w', encoding='utf-8') as f:
    f.write(cmp_text + "\n")

# --- [v36] 用全部历史数据训练实盘模型 ---
live_train = dm[dm['trade_date'] < SIGNAL_DATE].copy()
print(f"    实盘模型训练样本(截至{SIGNAL_DATE}前, 信号日一字板已放开): {len(live_train)}")
np.random.seed(SEED); random.seed(SEED)
reg_live, bin_live = train_models_df(live_train, FEATS)
# 实盘预测
print(f"\n[10] 今日实盘决策（信号日={SIGNAL_DATE} / 买入日={BUY_DATE}, 满仓模式）...")
# 信号日一字板放开(仅保留买入日 can_buy 这一散户必须约束)
live_train = dm[dm['trade_date'] < SIGNAL_DATE].copy()
print(f"    实盘模型训练样本(截至{SIGNAL_DATE}前, 信号日一字板已放开): {len(live_train)}")
np.random.seed(SEED); random.seed(SEED)
reg_live, bin_live = train_models_df(live_train, FEATS)
# dm 中 0708 行因无标签(real_ret=NaN)已被 dropna 删除, 需从 dm_full 重建信号日候选
live_cands = dm_full[(dm_full['trade_date'] == SIGNAL_DATE) & (dm_full['limit'] == 'U') & dm_full['is_main']].copy()   # 可交易=主板
live_cands = live_cands[~live_cands['is_st']].copy()   # [当日ST] 信号日当日非ST(无未来函数)   # ST 过滤
# 重建 B 配置所需特征(与 dm 口径一致); 注意: 信号日一字板不再剔除
live_cands['lup_sig']          = live_cands['up_limit_next']   # 次日真实涨停价(N+1涨跌停价已提前获得)
live_cands['lup_next']         = live_cands['lup_sig']
live_cands['open_gap_N1']      = (live_cands['next_open'] - live_cands['close']) / live_cands['close']
live_cands['open_to_limit_N1'] = (live_cands['lup_next'] - live_cands['next_open']) / live_cands['lup_next']
live_cands['can_buy']          = (live_cands['next_open'] < live_cands['lup_next']) & \
                                 live_cands['next_open'].notna() & (live_cands['next_open'] > 0)
live_cands = add_ladder_features(live_cands)    # (D) 梯队位置特征
# (G) 交互项: 连板高度 × 当日市场连板广度
_live_nzt = dm_full[dm_full['limit']=='U'].groupby('trade_date')['ts_code'].size().to_dict()
live_cands['n_zt_today'] = live_cands['trade_date'].map(_live_nzt).fillna(0.0)   # [修复] 与回测口径一致(0.0)
live_cands['ht_x_nzt']   = live_cands['limit_times'] * live_cands['n_zt_today']
# 候选不过滤一字板(仅保留买入日 can_buy)
print(f"    {SIGNAL_DATE} 涨停候选: {len(live_cands)} 只 (已剔除 ST; 信号日一字板已放开; can_buy 标记买不进)")
# v36 全仓模式: f=1.0 恒满仓, cap_single=1.0 无额外限制
f_today = 1.0
live_cands['pred_ret']  = reg_live.predict(xgb.DMatrix(live_cands[FEATS].values), iteration_range=(0, N_ROUNDS))
live_cands['pred_prob'] = bin_live.predict(xgb.DMatrix(live_cands[FEATS].values), iteration_range=(0, N_ROUNDS))
# [v35 双过滤] pred_ret>=2% + pred_prob>=0.6
cands_pred = live_cands[(live_cands['pred_ret'] >= 0.02) & (live_cands['pred_prob'] >= 0.6) & (live_cands['limit_times'] >= 2)] \
    .sort_values('pred_ret', ascending=False).copy()
buyable    = cands_pred[cands_pred['can_buy']].copy()   # 仅可买入(开盘未封板)
cands_pred['name'] = cands_pred['ts_code'].map(name_map)
buyable['name']    = buyable['ts_code'].map(name_map)
def fmt_live(r):
    code=r['ts_code']; name=r['name'] if isinstance(r['name'],str) else ''
    lup=r['lup_sig']; op=r['next_open']
    op_s=f"{op:.2f}" if pd.notna(op) else "缺失"
    flag="可买" if (pd.notna(op) and op < lup) else ("涨停开买不进" if pd.notna(op) else "开盘价缺失")
    return (f"  {code} {name:12s} pred={r['pred_ret']:.3%} prob={r['pred_prob']:.3f} "
            f"{SIGNAL_DATE}收={r['close']:.2f} 估涨停≈{lup:.2f} {BUY_DATE}开={op_s}[{flag}] "
            f"连板={int(r['limit_times'])} 换手={r['turnover_rate_f']:.1f}% "
            f"开盘缺口={r['open_gap_N1']:+.1%} 距涨停={r['open_to_limit_N1']:.1%}")
# 实盘部署: 等仓5只每票20%, 单吊100%
size_note = (f"今日总仓 f=1.0（100% 资金部署于候选），"
             f"5只模式每仓 20%，单吊模式全仓 1 只")
live_text_blocks=[]
live_text_blocks.append("【T+1 实盘边界】今日新买入的票(买入日当天)不可当日卖；14:56 判断'不涨停则收盘平'仅适用于【隔夜持仓】(持有>=1天)。买入日当天若断板，须持有至次日方可卖出。")
live_text_blocks.append(f"买入日 {BUY_DATE} 开盘买入候选（信号日 {SIGNAL_DATE} 涨停池 + 全仓模式, pred>=0.01, 已剔除 ST + 开盘买不进, 信号日一字板放开）:")
live_text_blocks.append(f"  [{size_note}]")
live_text_blocks.append(f"  >>> Top5 预期买入 (按 pred_ret 降序, 仅可买 can_buy):")
for _,r in buyable.head(5).iterrows(): live_text_blocks.append(fmt_live(r))
live_text_blocks.append(f"  >>> 单吊预期买入 (Top1 可买, 仓位同按 f 缩放):")
if len(buyable): live_text_blocks.append(fmt_live(buyable.iloc[0]))
else: live_text_blocks.append("  (无可买候选)")
if len(cands_pred) > len(buyable):
    live_text_blocks.append(f"  --- 满足 pred>=0.01 但涨停开买不进(已排除) {len(cands_pred)-len(buyable)} 只 ---")
    for _,r in cands_pred[~cands_pred['can_buy']].head(10).iterrows(): live_text_blocks.append(fmt_live(r))
out_cols=['ts_code','name','pred_ret','pred_prob','close','lup_sig','next_open','limit_times',
          'turnover_rate_f','open_gap_N1','open_to_limit_N1']
# live 候选输出已交由 v35_fast 极速版, 全量版不再生成
print("    [v35] live 候选输出已交由 v35_fast 极速版")
live_text="\n".join(live_text_blocks)
print("\n"+live_text)

print("\n"+"="*70); print("DONE (v35) - 全仓双模式(满仓单吊+等仓5只), 无仓位限制, 拼接修复, cum_portfolio修正"); print("="*70)
