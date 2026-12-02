#!/usr/bin/env python3
import pickle
import numpy as np

# Загружаем модель
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

print("Информация о модели:")
print("="*60)

for key, value in model_data.items():
    if key == 'model':
        print(f"{key}: {type(value).__name__}")
        if hasattr(value, 'coef_'):
            print(f"  - коэффициентов: {len(value.coef_)}")
        if hasattr(value, 'intercept_'):
            print(f"  - intercept: {value.intercept_}")
    elif key == 'feature_names':
        print(f"{key}: {len(value)} признаков")
    elif key == 'top_models':
        print(f"{key}: {value[:5]}...")
    elif key == 'medians':
        print(f"{key}: {len(value)} медиан")
    elif key in ['cat_cols', 'num_cols']:
        print(f"{key}: {value}")
    else:
        print(f"{key}: {type(value).__name__}")

print("\n" + "="*60)
print("Тест модели с простыми данными:")
print("="*60)

# Создаём вектор признаков из нулей
X_test = np.zeros((1, len(model_data['feature_names'])))

# Устанавливаем базовые значения
# Найдём индексы ключевых признаков
feature_names = model_data['feature_names']

# Установим значения по индексам
if 'year' in feature_names:
    idx = feature_names.index('year')
    X_test[0, idx] = 2014
    print(f"year (idx={idx}): 2014")

if 'km_driven' in feature_names:
    idx = feature_names.index('km_driven')
    X_test[0, idx] = 145500
    print(f"km_driven (idx={idx}): 145500")

if 'max_power' in feature_names:
    idx = feature_names.index('max_power')
    X_test[0, idx] = 74
    print(f"max_power (idx={idx}): 74")

# Предсказание БЕЗ скейлера
model = model_data['model']
pred_no_scaler = model.predict(X_test)
print(f"\nПредсказание БЕЗ скейлера: {pred_no_scaler[0]:,.2f}")

# Предсказание С скейлером
scaler = model_data.get('scaler')
if scaler is not None:
    X_scaled = scaler.transform(X_test)
    pred_with_scaler = model.predict(X_scaled)
    print(f"Предсказание С скейлером: {pred_with_scaler[0]:,.2f}")
    
    # Проверим, используется ли log
    pred_exp = np.expm1(pred_with_scaler[0])
    print(f"После expm1: {pred_exp:,.2f}")

print("\n" + "="*60)
print("Статистика коэффициентов модели:")
if hasattr(model, 'coef_'):
    coefs = model.coef_
    print(f"  - Всего коэффициентов: {len(coefs)}")
    print(f"  - Мин: {coefs.min():.6f}")
    print(f"  - Макс: {coefs.max():.6f}")
    print(f"  - Среднее: {coefs.mean():.6f}")
    print(f"  - Медиана: {np.median(coefs):.6f}")
    print(f"  - Нулевых: {(coefs == 0).sum()}")
    
    # Топ-5 признаков
    top_indices = np.argsort(np.abs(coefs))[-5:][::-1]
    print("\n  Топ-5 признаков по важности:")
    for i, idx in enumerate(top_indices, 1):
        print(f"    {i}. {feature_names[idx]}: {coefs[idx]:.6f}")
