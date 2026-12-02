"""
Простой тест функции make_prediction
"""
import pandas as pd
import pickle
import sys

# Добавим текущую директорию в путь
sys.path.insert(0, '.')

# Загрузка модели
print("Загрузка модели...")
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

print(f"✅ Модель загружена")
print(f"Ключи: {list(model_data.keys())}")

# Загрузка функций из app.py
from app import preprocess_data, make_prediction

# Создание тестового примера
test_data = pd.DataFrame({
    'name': ['Maruti Swift Dzire VDI'],
    'year': [2014],
    'km_driven': [145500],
    'fuel': ['Diesel'],
    'seller_type': ['Individual'],
    'transmission': ['Manual'],
    'owner': ['First Owner'],
    'mileage': ['23.4 kmpl'],
    'engine': ['1248 CC'],
    'max_power': ['74 bhp'],
    'torque': ['190Nm@ 2000rpm'],
    'seats': [5]
})

print("\nИсходные данные:")
print(test_data.T)

# Пробуем предсказание
print("\n" + "="*60)
print("ТЕСТИРОВАНИЕ ПРЕДСКАЗАНИЯ")
print("="*60)

try:
    prediction = make_prediction(test_data, model_data)
    
    if prediction is not None:
        print(f"\n{'='*60}")
        print(f"✅ УСПЕШНО!")
        print(f"ПРЕДСКАЗАННАЯ ЦЕНА: ₹{prediction[0]:,.0f}")
        print(f"{'='*60}")
    else:
        print("\n❌ Предсказание вернуло None")
        
except Exception as e:
    print(f"\n❌ ОШИБКА: {e}")
    import traceback
    traceback.print_exc()
