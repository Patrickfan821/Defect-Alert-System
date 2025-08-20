import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA
import numpy as np

# 修复中文和符号乱码问题
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False

# -------------------------------
# 1. 读取 CSV 数据
# -------------------------------
df = pd.read_csv('每日缺陷数量.csv', parse_dates=['Date'])
df.set_index('Date', inplace=True)

# 只保留最近12个月
one_year_ago = df.index.max() - pd.DateOffset(months=12)
df = df[df.index >= one_year_ago]


# -------------------------------
# 2. ARIMA建模
# -------------------------------
print("训练 ARIMA 模型中...")
model = ARIMA(df['DefectCount'], order=(2, 1, 2))
model_fit = model.fit()
print("模型训练完成。\n")

# -------------------------------
# 3. 残差异常检测（历史）
# -------------------------------
residuals = model_fit.resid
mean_resid = residuals.mean()
std_resid = residuals.std()

# 定义异常为：残差超过 ±2σ（可调）
df['Anomaly'] = abs(residuals) > (2 * std_resid)

# -------------------------------
# 4. 预测未来7天
# -------------------------------
forecast_steps = 7
forecast = model_fit.forecast(steps=forecast_steps)
forecast_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(days=1), periods=forecast_steps)
forecast.index = forecast_dates

# -------------------------------
# 5. 阈值报警判断
# -------------------------------
ALARM_THRESHOLD = 10  # 自定义报警阈值
alarms = forecast[forecast > ALARM_THRESHOLD]

if not alarms.empty:
    print("\n⚠️ 以下预测值超过报警阈值 (", ALARM_THRESHOLD, ") ：\n")
    print(alarms)
else:
    print("\n✅ 所有预测值低于报警阈值（", ALARM_THRESHOLD, "）")

# -------------------------------
# 6. 图表展示（异常点 + 预测）
# -------------------------------
plt.figure(figsize=(10, 6))

# 原始数据
df['DefectCount'].plot(label='History Data', marker='o')

# 异常点高亮
plt.scatter(df[df['Anomaly']].index, df[df['Anomaly']]['DefectCount'], color='red', label='Anomaly', zorder=5)

# 预测结果
forecast.plot(label='Forecast', linestyle='--', marker='x')

# 时间轴格式化
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
plt.xticks(rotation=45)

# 图表美化
plt.title("ARIMA Defect Trend + Anomaly + Alarm Threshold")
plt.xlabel("Month")
plt.ylabel("Defect Count")
plt.axhline(y=ALARM_THRESHOLD, color='orange', linestyle=':', label='Alarm Threshold')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------------------
# 7. 控制台打印预测结果
# -------------------------------
print("\n📈 未来7天缺陷预测：\n")
print(forecast)