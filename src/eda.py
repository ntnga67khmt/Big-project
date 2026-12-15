"""NV4: Ve 12 bieu do, kiem dinh va xuat nhan xet tu du lieu NV3.
Chay: python src/eda.py (tu thu muc goc cua du an).
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

FIGURES = Path('figures')
REPORT = Path('report')
STATUSES = ['ON_TIME', 'LATE', 'NOT_SUBMITTED']
COLORS = ['#31866b', '#e49b35', '#be5665']


def save(fig, name):
    """Luu hinh PNG, giai phong bo nho."""
    fig.tight_layout()
    fig.savefig(FIGURES / (name + '.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Da ve:', name)


def rate_table(df, group):
    """Ty le LATE tren moi cap hop le, CI Wilson 95% theo dong."""
    out = df.groupby(group, observed=True, dropna=False)['late'].agg(n='size', k='sum')
    p = out['k'] / out['n']
    z = 1.95996398454
    denom = 1 + z*z/out['n']
    center = (p + z*z/(2*out['n'])) / denom
    half = z*np.sqrt(p*(1-p)/out['n'] + z*z/(4*out['n']**2)) / denom
    out['rate'] = p*100
    out['low'] = (center-half).clip(0, 1)*100
    out['high'] = (center+half).clip(0, 1)*100
    return out


def rate_note(tab):
    if tab.empty:
        return 'Không có nhóm dữ liệu hợp lệ để so sánh.'
    hi, lo = tab['rate'].idxmax(), tab['rate'].idxmin()
    return (f'Tỷ lệ LATE cao nhất ở nhóm {hi}: {tab.loc[hi, "rate"]:.2f}% '
            f'(n={int(tab.loc[hi, "n"])}); thấp nhất ở nhóm {lo}: '
            f'{tab.loc[lo, "rate"]:.2f}% (n={int(tab.loc[lo, "n"])}).')


def rate_plot(ax, tab, kind='bar', ci=False):
    x = np.arange(len(tab))
    y = tab['rate'].to_numpy()
    if kind == 'line':
        ax.plot(x, y, 'o-', color='#286ba4')
    else:
        ax.bar(x, y, color='#4788bb')
    if ci and len(tab):
        err = np.maximum(0, np.vstack([y-tab['low'].to_numpy(), tab['high'].to_numpy()-y]))
        ax.errorbar(x, y, yerr=err, fmt='none', color='#555555', capsize=3)
    ax.set_xticks(x, [str(v) for v in tab.index], rotation=25, ha='right')
    ax.set_ylabel('Ty le LATE (%)')
    ax.set_ylim(bottom=0)


def stack_plot(ax, tab):
    tab.plot(kind='bar', stacked=True, ax=ax, color=COLORS[:len(tab.columns)], width=.75)
    ax.set_ylabel('Ty le (%)')
    ax.set_ylim(0, 100)
    ax.tick_params(axis='x', rotation=20)
    ax.legend(title=None, fontsize=8)


def plot01(df):
    tab = pd.crosstab(df['code_module'], df['status'], normalize='index').reindex(columns=STATUSES, fill_value=0)*100
    fig, ax = plt.subplots(figsize=(9, 5))
    stack_plot(ax, tab)
    ax.set(title='Trang thai nop bai theo module', xlabel='Module')
    save(fig, '01_status_by_module')
    return rate_note(rate_table(df, 'code_module')) + f' Nhóm có tỷ lệ không nộp cao nhất: {tab["NOT_SUBMITTED"].idxmax()}.'


def plot02(df):
    # Chi xet bai da nop; gia tri am la nop som, khong phai loi.
    values = df.loc[df['status'].isin(['ON_TIME','LATE']), 'lateness_days'].dropna()
    fig, ax = plt.subplots(figsize=(9,5))
    ax.hist(values, bins=60, color='#4788bb', edgecolor='white')
    ax.axvline(0, color='#be5665', linestyle='--', label='Deadline')
    ax.set(title='Phan bo lateness_days (bai da nop)', xlabel='Ngay nop - han nop (ngay)', ylabel='Tan suat')
    ax.legend()
    save(fig, '02_lateness_histogram')
    late = values[values>0]
    if late.empty:
        return 'Không có bài nộp trễ trong mẫu. Giá trị âm biểu thị nộp sớm.'
    return f'Trong {len(late):,} bài nộp trễ có ngày nộp hợp lệ, trung vị độ trễ là {late.median():.2f} ngày. Giá trị âm trên biểu đồ biểu thị nộp sớm.'


def plot03(df):
    tab = rate_table(df, ['assessment_type','weight_band'])
    wide = tab['rate'].unstack('assessment_type')
    fig, ax = plt.subplots(figsize=(9,5))
    wide.plot(kind='bar', ax=ax, color=['#4788bb','#e49b35'])
    ax.set(title='Ty le tre theo loai bai va trong so', xlabel='Trong so (%)', ylabel='Ty le LATE (%)')
    ax.tick_params(axis='x',rotation=20)
    save(fig, '03_type_weight')
    return rate_note(tab) + ' Cần so sánh các nhóm có kích thước mẫu tương đương.'


def plot04(df):
    tab = rate_table(df, 'crowding_band')
    fig, ax = plt.subplots(figsize=(8,5))
    rate_plot(ax, tab, 'line', True)
    ax.set(title='Deadline chong nhau va ty le tre', xlabel='So deadline khac trong +/-7 ngay')
    save(fig, '04_crowding_7d')
    tab.to_csv(REPORT/'crowding_rates.csv', encoding='utf-8-sig')
    return rate_note(tab) + ' Khoảng tin cậy Wilson 95% theo dòng chỉ mang tính mô tả; xem Odds Ratio để so sánh nhóm >=2 với nhóm 0.'


def plot05(df):
    tab = rate_table(df, 'order_in_module')
    fig, ax = plt.subplots(figsize=(9,5))
    rate_plot(ax, tab)
    ax.set(title='Ty le tre theo thu tu bai', xlabel='Thu tu bai trong module')
    save(fig, '05_assessment_order')
    return rate_note(tab) + ' Khác biệt theo thứ tự chưa chứng minh sinh viên mệt mỏi về cuối kỳ.'


def plot06(df):
    fig, axes = plt.subplots(1,3,figsize=(16,6))
    notes=[]
    for ax, col in zip(axes, ['age_band','highest_education','imd_band']):
        tab=rate_table(df,col)
        rate_plot(ax,tab)
        ax.set_title(col)
        notes.append(col+': '+rate_note(tab))
    save(fig,'06_student_groups')
    return ' '.join(notes)


def plot07(df):
    tab = rate_table(df,['code_module','assessment_type'])
    fig,ax=plt.subplots(figsize=(7,5))
    sns.heatmap(tab['rate'].unstack(), annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, cbar_kws={'label':'Ty le LATE (%)'})
    ax.set_title('Ty le tre theo module va loai bai')
    save(fig,'07_module_type_heatmap')
    return rate_note(tab)+' Ô trống là tổ hợp không có dữ liệu, không phải tỷ lệ 0%.'


def plot08(df):
    tab=rate_table(df,'activity_band')
    fig,ax=plt.subplots(figsize=(9,5))
    rate_plot(ax,tab,'line',True)
    ax.set(title='Hoat dong truoc T va ty le tre', xlabel='Nhom luot nhap 14 ngay')
    save(fig,'08_activity')
    tab.to_csv(REPORT/'activity_rates.csv', encoding='utf-8-sig')
    return rate_note(tab)+' Nhóm lượt nhấp được chia theo phân vị, có nhóm 0 riêng; khoảng tin cậy Wilson 95% theo dòng.'


def plot09(df):
    tab=rate_table(df,'history_band')
    fig,ax=plt.subplots(figsize=(8,5))
    rate_plot(ax,tab,'line',True)
    ax.set(title='Lich su nop tre va ty le tre',xlabel='So bai tre da biet truoc T')
    save(fig,'09_prior_late')
    tab.to_csv(REPORT/'history_rates.csv', encoding='utf-8-sig')
    return rate_note(tab)+' Nhóm không có lịch sử được tách riêng khỏi nhóm có lịch sử nhưng chưa từng trễ.'


def plot10(df):
    tab=rate_table(df,'code_presentation')
    fig,ax=plt.subplots(figsize=(8,5))
    rate_plot(ax,tab)
    ax.set(title='Ty le tre theo dot hoc',xlabel='Dot hoc')
    save(fig,'10_presentation')
    return rate_note(tab)+' Khác biệt có thể liên quan đến thành phần module và sinh viên ở từng đợt.'


def plot11(df):
    names=['weight','deadline_day','order_in_module','gap_prev_days','module_length','crowding_7d','crowding_14d','weight_due_7d','other_crowding_7d','other_crowding_14d','num_of_prev_attempts','studied_credits','date_registration','clicks_14d','active_days_14d','clicks_total','prior_late','prior_mean_lateness','has_history']
    corr=df[names].corr()
    fig,ax=plt.subplots(figsize=(13,11))
    sns.heatmap(corr, cmap='vlag', center=0, vmin=-1,vmax=1,ax=ax, square=True)
    ax.set_title('Tuong quan Pearson giua cac dac trung so')
    save(fig,'11_correlation')
    pairs=corr.where(np.triu(np.ones(corr.shape,dtype=bool),k=1)).stack()
    if pairs.empty:
        return 'Không đủ biến có phương sai để tính tương quan. Tương quan không chứng minh nhân quả.'
    key=pairs.abs().idxmax()
    return f'Cặp có |r| lớn nhất là {key[0]} và {key[1]} (r={pairs.loc[key]:.3f}). Tương quan không chứng minh nhân quả; các cột không có phương sai có thể hiện ô trống.'


def plot12(df):
    tab=pd.crosstab(df['status'],df['final_result'],normalize='index')*100
    tab=tab.reindex(STATUSES).dropna(how='all')
    fig,ax=plt.subplots(figsize=(9,5))
    tab.plot(kind='bar',stacked=True,ax=ax,colormap='Set2')
    ax.set(title='Ket qua cuoi ky theo trang thai nop bai', xlabel='Trang thai',ylabel='Ty le (%)',ylim=(0,100))
    ax.tick_params(axis='x',rotation=15)
    ax.legend(title='final_result')
    save(fig,'12_final_result')
    return 'Biểu đồ mô tả kết quả cuối kỳ theo từng trạng thái nộp bài. final_result chỉ dùng để phân tích khám phá, không dùng làm đặc trưng dự đoán.' + (' Tỷ lệ Pass ở các nhóm: '+', '.join(f'{k}: {v:.1f}%' for k,v in tab['Pass'].items())+'.' if 'Pass' in tab else '')


def odds_ratio(df, label, outcome):
    """So sanh crowding >=2 voi 0; bo qua nhom 1. CI Wald 95%."""
    d=df[df['crowding_7d'].eq(0)|df['crowding_7d'].ge(2)]
    high=d['crowding_7d'].ge(2)
    event=d[outcome].astype(bool)
    a=int((high&event).sum()); b=int((high&~event).sum())
    c=int((~high&event).sum()); e=int((~high&~event).sum())
    row={'group':label,'outcome':outcome,'high_event':a,'high_no_event':b,'zero_event':c,'zero_no_event':e,
         'high_rate_percent':100*a/(a+b) if a+b else np.nan,'zero_rate_percent':100*c/(c+e) if c+e else np.nan,
         'odds_ratio':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p_value_fisher':np.nan,'note':''}
    if min(a+b,c+e,a+c,b+e)==0:
        row['note']='Khong du hai nhom phoi nhiem hoac hai ket cuc'
        return row
    arr=np.array([a,b,c,e],dtype=float)
    if (arr==0).any():
        arr+=.5
        row['note']='Haldane-Anscombe +0.5 cho CI/OR'
    a1,b1,c1,e1=arr
    logor=np.log(a1)+np.log(e1)-np.log(b1)-np.log(c1)
    se=np.sqrt(np.sum(1/arr))
    row.update(odds_ratio=np.exp(logor),ci_low=np.exp(logor-1.96*se),ci_high=np.exp(logor+1.96*se),p_value_fisher=stats.fisher_exact([[a,b],[c,e]])[1])
    return row


def statistical_tests(df):
    """Kiem dinh va do lon hieu ung. Ket qua mo ta theo dong."""
    results=[]
    for col in ['code_module','age_band','highest_education']:
        tab=pd.crosstab(df['status'],df[col])
        n=tab.to_numpy().sum()
        if min(tab.shape)<2 or n==0:
            continue
        chi,p,dof,expected=stats.chi2_contingency(tab)
        v=np.sqrt(chi/(n*min(tab.shape[0]-1,tab.shape[1]-1)))
        results.append({'test':'Chi-square','comparison':col,'statistic':chi,'p_value':p,'effect_name':'Cramer V','effect_size':v,'n':n,'note':f'Expected <5: {(expected<5).sum()}'})
    # So sanh lateness_days cua cac bai da nop, giu ca gia tri am.
    submitted=df.loc[df['status'].isin(['ON_TIME','LATE'])].dropna(subset=['lateness_days'])
    samples={str(k):g['lateness_days'].to_numpy() for k,g in submitted.groupby('code_module', observed=True) if len(g)}
    n=sum(map(len,samples.values())); k=len(samples)
    if k>=2 and n>k:
        pooled=np.concatenate(list(samples.values()))
        if np.ptp(pooled)>0:
            h,p=stats.kruskal(*samples.values())
            results.append({'test':'Kruskal-Wallis','comparison':'lateness_days by module','statistic':h,'p_value':p,'effect_name':'epsilon_squared','effect_size':max(0,(h-k+1)/(n-k)),'n':n,'note':'(H-k+1)/(n-k)'})
        pairs=list(combinations(samples,2))
        for a,b in pairs:
            x,y=samples[a],samples[b]
            u,p=stats.mannwhitneyu(x,y,alternative='two-sided',method='asymptotic')
            results.append({'test':'Mann-Whitney U','comparison':f'{a} vs {b}','statistic':u,'p_value':p,'p_bonferroni':min(1,p*len(pairs)),'effect_name':'rank_biserial','effect_size':2*u/(len(x)*len(y))-1,'n':len(x)+len(y),'note':f'{len(pairs)} pairwise tests'})
    stats_df=pd.DataFrame(results)
    stats_df.to_csv(REPORT/'statistical_tests.csv',index=False,encoding='utf-8-sig')
    rows=[]
    # LATE la ket cuc chinh; risk la LATE hoac NOT_SUBMITTED.
    for outcome in ['late','risk']:
        rows.append(odds_ratio(df,'ALL',outcome))
        for (kind,weight),part in df.groupby(['assessment_type','weight_band'],observed=True):
            rows.append(odds_ratio(part,f'{kind} / {weight}',outcome))
        for module,part in df.groupby('code_module',observed=True):
            rows.append(odds_ratio(part,f'Module {module}',outcome))
    ors=pd.DataFrame(rows)
    ors.to_csv(REPORT/'odds_ratios.csv',index=False,encoding='utf-8-sig')
    return stats_df,ors


def prepare(df):
    """Tao bien nhom chi cho EDA, khong sua file features.parquet."""
    df=df.copy()
    if df.empty or not df['status'].isin(STATUSES).all():
        raise ValueError('Du lieu rong hoac status khong hop le')
    df['late']=df['status'].eq('LATE').astype(int)
    df['risk']=df['status'].ne('ON_TIME').astype(int)
    for col in ['age_band','highest_education','imd_band','final_result']:
        df[col]=df[col].astype('string').fillna('Unknown')
    df['weight_band']=pd.cut(df['weight'],[-np.inf,10,20,30,np.inf],labels=['<=10','10-20','20-30','>30'])
    df['crowding_band']=pd.cut(df['crowding_7d'],[-np.inf,0,1,np.inf],labels=['0','1','>=2'])
    df['history_band']=pd.Categorical(np.select([df['prior_late'].isna(),df['prior_late'].eq(0),df['prior_late'].eq(1)],['No history','0','1'],default='>=2'),categories=['No history','0','1','>=2'],ordered=True)
    activity=pd.Series('Unknown',index=df.index,dtype='object')
    activity.loc[df['clicks_14d'].eq(0)]='0'
    positive=df['clicks_14d'].gt(0)
    labels=[]
    if positive.any():
        if df.loc[positive,'clicks_14d'].nunique()==1:
            labels=['Positive']; activity.loc[positive]='Positive'
        else:
            bins=pd.qcut(df.loc[positive,'clicks_14d'],q=4,duplicates='drop')
            if len(bins.cat.categories)==0:
                labels=['Positive']; activity.loc[positive]='Positive'
            else:
                labels=[str(x) for x in bins.cat.categories]
                activity.loc[positive]=bins.astype(str)
    df['activity_band']=pd.Categorical(activity,categories=['0']+labels+['Unknown'],ordered=True)
    return df


def run_eda(df):
    FIGURES.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    sns.set_theme(style='whitegrid')
    df=prepare(df)
    plots=[plot01,plot02,plot03,plot04,plot05,plot06,plot07,plot08,plot09,plot10,plot11,plot12]
    notes=['# NV4 - Nhan xet bieu do va kiem dinh','',f'So cap sinh vien - bai tap: {len(df):,}.','',
           'Ty le LATE = so bai LATE / tong so cap hop le (gom ca NOT_SUBMITTED). Risk = LATE + NOT_SUBMITTED.','',
           'Các khoảng tin cậy và p-value tính theo dòng, chưa điều chỉnh phụ thuộc giữa nhiều bài của cùng sinh viên hoặc cùng bài đánh giá; có thể quá hẹp/lạc quan. Đây là phân tích khám phá, không khẳng định nhân quả.','']
    for i,plot in enumerate(plots,1):
        notes.extend([f'## Bieu do {i:02d}',plot(df),''])
    tests,ors=statistical_tests(df)
    notes.extend(['## Kiem dinh thong ke','Xem statistical_tests.csv va odds_ratios.csv. Mann-Whitney duoc hieu chinh Bonferroni.'])
    for _,r in ors[ors['group'].eq('ALL')].iterrows():
        if pd.isna(r['odds_ratio']):
            notes.append(f"- {r['outcome']}: Khong du du lieu de tinh OR.")
        else:
            notes.append(f"- {r['outcome']}: OR = {r['odds_ratio']:.3f}, CI 95% [{r['ci_low']:.3f}, {r['ci_high']:.3f}]; nhom >=2: {r['high_rate_percent']:.2f}%, nhom 0: {r['zero_rate_percent']:.2f}%.")
    notes.extend(['','OR do ty so odds, khong phai ty so xac suat. Can doc cac nhom loai bai/trong so/module de xem ket qua co dong nhat hay khong.','',
                  'Nhóm cần kiểm tra lại hình và nhận xét trước khi nộp báo cáo; không diễn giải mối liên hệ thành nguyên nhân.'])
    (REPORT/'eda_notes.md').write_text('\n'.join(notes)+'\n',encoding='utf-8')
    print('\nDa tao 12 bieu do va bao cao kiem dinh NV4!')


if __name__=='__main__':
    path=Path('data/processed/features.parquet')
    if not path.is_file():
        raise SystemExit('Thieu features.parquet. Hay chay python src/features.py truoc.')
    print('Dang doc du lieu NV3...')
    run_eda(pd.read_parquet(path))
