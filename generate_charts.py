import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── Synthetic Dataset ─────────────────────────────────────────────────────────
n = 1000
categories   = ['Electronics', 'Clothing', 'Books', 'Home & Garden', 'Sports', 'Beauty']
sentiments   = ['Positive', 'Neutral', 'Negative']
cat_weights  = [0.25, 0.20, 0.15, 0.18, 0.12, 0.10]
sent_weights = [0.60, 0.25, 0.15]

df = pd.DataFrame({
    'review_id' : range(1, n + 1),
    'category'  : np.random.choice(categories, n, p=cat_weights),
    'sentiment' : np.random.choice(sentiments,  n, p=sent_weights),
    'rating'    : np.random.choice([1, 2, 3, 4, 5], n, p=[0.07, 0.10, 0.18, 0.30, 0.35]),
    'month'     : np.random.choice(range(1, 13), n),
    'helpfulness': np.random.randint(0, 51, n),
})
df['year'] = np.where(df['month'] <= 6, 2023, 2024)

# ── Palette ──────────────────────────────────────────────────────────────────
COLORS = {
    'Positive': '#2196F3',
    'Neutral' : '#FF9800',
    'Negative': '#F44336',
}
CAT_PAL  = ['#1565C0','#0288D1','#26C6DA','#00897B','#43A047','#7CB342']
BLUE     = '#1565C0'
BG       = '#F8FAFC'

plt.rcParams.update({
    'font.family'  : 'DejaVu Sans',
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
    'axes.facecolor': BG,
    'figure.facecolor': 'white',
})

# ── Fig 1: Sentiment Bar Plot ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
sent_counts = df['sentiment'].value_counts().reindex(sentiments)
bars = ax.bar(sent_counts.index, sent_counts.values,
              color=[COLORS[s] for s in sent_counts.index],
              edgecolor='white', linewidth=1.5, width=0.55)
for bar, val in zip(bars, sent_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 8,
            f'{val}\n({val/n*100:.1f}%)', ha='center', va='bottom',
            fontsize=11, fontweight='bold', color='#333')
ax.set_title('Overall Sentiment Distribution', fontsize=15, fontweight='bold', pad=14)
ax.set_xlabel('Sentiment', fontsize=12)
ax.set_ylabel('Number of Reviews', fontsize=12)
ax.set_ylim(0, sent_counts.max() * 1.2)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('/home/claude/fig1_sentiment_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 1 saved")

# ── Fig 2: Rating Distribution ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
rating_counts = df['rating'].value_counts().sort_index()
bars = ax.bar(rating_counts.index, rating_counts.values,
              color=[BLUE if r >= 4 else '#90A4AE' if r == 3 else '#EF5350' for r in rating_counts.index],
              edgecolor='white', linewidth=1.5, width=0.6)
for bar, val in zip(bars, rating_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 4,
            str(val), ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_title('Rating Distribution (1–5 Stars)', fontsize=15, fontweight='bold', pad=14)
ax.set_xlabel('Star Rating', fontsize=12)
ax.set_ylabel('Number of Reviews', fontsize=12)
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(['★', '★★', '★★★', '★★★★', '★★★★★'], fontsize=13)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig('/home/claude/fig2_rating_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 2 saved")

# ── Fig 3: Sentiment by Category (Stacked Bar) ───────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
ct = pd.crosstab(df['category'], df['sentiment'], normalize='index') * 100
ct = ct.reindex(columns=sentiments)[['Positive','Neutral','Negative']]
ct_sorted = ct.sort_values('Positive', ascending=True)
bottom_pos = np.zeros(len(ct_sorted))
for sent, color in [('Positive','#2196F3'),('Neutral','#FF9800'),('Negative','#F44336')]:
    vals = ct_sorted[sent].values
    bars = ax.barh(ct_sorted.index, vals, left=bottom_pos, color=color,
                   label=sent, edgecolor='white', linewidth=0.8)
    for bar, val in zip(bars, vals):
        if val > 5:
            ax.text(bar.get_x() + val/2, bar.get_y() + bar.get_height()/2,
                    f'{val:.0f}%', ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white')
    bottom_pos += vals
ax.set_title('Sentiment Breakdown by Product Category', fontsize=15, fontweight='bold', pad=14)
ax.set_xlabel('Percentage (%)', fontsize=12)
ax.set_xlim(0, 100)
ax.legend(loc='lower right', fontsize=11)
ax.grid(axis='x', linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/fig3_category_sentiment.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 3 saved")

# ── Fig 4: Monthly Trend ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
monthly = df.groupby(['month', 'sentiment']).size().unstack(fill_value=0)
for sent, color in COLORS.items():
    if sent in monthly.columns:
        ax.plot(monthly.index, monthly[sent], marker='o', color=color,
                linewidth=2.5, markersize=6, label=sent)
        ax.fill_between(monthly.index, monthly[sent], alpha=0.08, color=color)
ax.set_title('Monthly Sentiment Trend', fontsize=15, fontweight='bold', pad=14)
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel('Number of Reviews', fontsize=12)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                    'Jul','Aug','Sep','Oct','Nov','Dec'], fontsize=10)
ax.legend(fontsize=11)
ax.grid(linestyle='--', alpha=0.35)
plt.tight_layout()
plt.savefig('/home/claude/fig4_monthly_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 4 saved")

# ── Fig 5: Average Rating by Category ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
avg_rating = df.groupby('category')['rating'].mean().sort_values(ascending=False)
bars = ax.bar(avg_rating.index, avg_rating.values,
              color=CAT_PAL, edgecolor='white', linewidth=1.5, width=0.55)
for bar, val in zip(bars, avg_rating.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f'{val:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax.set_title('Average Star Rating by Product Category', fontsize=15, fontweight='bold', pad=14)
ax.set_xlabel('Category', fontsize=12)
ax.set_ylabel('Average Rating', fontsize=12)
ax.set_ylim(0, 5.5)
ax.axhline(y=avg_rating.mean(), color='gray', linestyle='--', alpha=0.6, label=f'Overall Avg: {avg_rating.mean():.2f}')
ax.legend(fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig('/home/claude/fig5_avg_rating_category.png', dpi=150, bbox_inches='tight')
plt.close()
print("Fig 5 saved")

# ── Statistics Summary ────────────────────────────────────────────────────────
stats = {
    'total_reviews'    : n,
    'avg_rating'       : round(df['rating'].mean(), 2),
    'positive_pct'     : round((df['sentiment']=='Positive').mean()*100, 1),
    'neutral_pct'      : round((df['sentiment']=='Neutral').mean()*100,  1),
    'negative_pct'     : round((df['sentiment']=='Negative').mean()*100, 1),
    'top_category'     : df['category'].value_counts().idxmax(),
    'top_cat_count'    : int(df['category'].value_counts().max()),
    'five_star_pct'    : round((df['rating']==5).mean()*100, 1),
    'one_star_pct'     : round((df['rating']==1).mean()*100, 1),
    'avg_helpfulness'  : round(df['helpfulness'].mean(), 1),
}
import json
with open('/home/claude/stats.json', 'w') as f:
    json.dump(stats, f, indent=2)
print("Stats saved:", stats)
