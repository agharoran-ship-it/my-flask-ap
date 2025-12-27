import numpy as np
from sklearn.linear_model import LinearRegression
import pickle

# 1. تجهيز بيانات بسيطة (مثلاً: العلاقة بين سنوات الخبرة والراتب)
# X: سنوات الخبرة، y: الراتب
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500, 10500])

# 2. إنشاء وتدريب النموذج
model = LinearRegression()
model.fit(X, y)

# 3. حفظ النموذج في ملف لاستخدامه لاحقاً في Flask
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("تم تدريب النموذج وحفظه بنجاح في ملف model.pkl")
