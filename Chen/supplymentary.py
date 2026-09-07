import numpy as np
from scipy.stats import linregress

# 原始数据
n_sample = np.array([10, 32, 100, 316, 1000, 3162, 10000, 31622, 100000])
average_error = np.array([0.10390271965776643, 0.06535134537893106, 0.030747008852353375,
                          0.024596995011844425, 0.008279921444662719, 0.004823516071221778,
                          0.004656818051501865, 0.00132086320699909, 0.001121614062239873])

# 对数变换
log_n_sample = np.log(n_sample)  # 取自然对数
log_average_error = np.log(average_error)

print("log_n_sample:", log_n_sample)
# 使用线性回归拟合
slope, intercept, r_value, p_value, std_err = linregress(log_n_sample, log_average_error)

# 输出结果
print(f"斜率 (Slope): {slope}")
print(f"截距 (Intercept): {intercept}")
print(f"R-squared: {r_value**2}")