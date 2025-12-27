from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# تحميل النموذج المحفوظ
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # الحصول على القيمة المدخلة من النموذج (مثلاً سنوات الخبرة)
    try:
        experience = float(request.form['experience'])
        
        # تحويل القيمة إلى مصفوفة مناسبة للنموذج
        prediction_input = np.array([[experience]])
        
        # إجراء التنبؤ
        prediction = model.predict(prediction_input)
        
        # تقريب النتيجة
        output = round(prediction[0], 2)
        
        return render_template('index.html', prediction_text=f'الراتب المتوقع هو: {output} ريال')
    except Exception as e:
        return render_template('index.html', prediction_text=f'خطأ: {str(e)}')

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
