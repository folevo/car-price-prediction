#!/usr/bin/env python3
import pandas as pd
import pickle
import numpy as np
import sys

# Загружаем модель
print("Загружаем модель...")
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

print("✓ Модель загружена успешно")
print(f"  - cat_cols: {model_data['cat_cols']}")
print(f"  - num_cols: {model_data['num_cols']}")
print(f"  - feature_names (всего {len(model_data['feature_names'])})")

# Создаём тестовые данные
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

print("\n" + "="*60)
print("Тестовые данные:")
print(test_data.to_dict('records')[0])

# Предобработка
print("\n" + "="*60)
print("Предобработка данных...")

# Извлечение числовых значений
df = test_data.copy()

# mileage
df['mileage'] = df['mileage'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

# engine
df['engine'] = df['engine'].astype(str).str.extract(r'(\d+)')[0].astype(float)

# max_power
df['max_power'] = df['max_power'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)

# torque
torque_values = df['torque'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
is_kgm = df['torque'].astype(str).str.contains('kgm', case=False, na=False)
torque_values = np.where(is_kgm, torque_values * 9.80665, torque_values)
rpm_values = df['torque'].astype(str).str.extract(r'@?\s*(\d+,?\d*)')[0]
rpm_values = rpm_values.str.replace(',', '').astype(float)
df['torque'] = torque_values
df['max_torque_rpm'] = rpm_values

# Feature Engineering
# 1. brand и brand_model
df['brand'] = df['name'].str.split().str[0].str.strip()
df['brand_model'] = (
    df['name'].str.split().str[0].fillna('') + ' ' + 
    df['name'].str.split().str[1].fillna('')
).str.strip()
df['brand_model'] = df['brand_model'].str.strip()

# Проверка с top_models
top_models = model_data.get('top_models', [])
if top_models and 'brand_model' in df.columns:
    df['brand_model'] = df['brand_model'].apply(
        lambda x: x if x in top_models else 'Other'
    )

# 2. age
current_year = 2020
df['age'] = current_year - df['year']
df['age_sq'] = df['age'] ** 2

# 3. power_per_liter
df['power_per_liter'] = df['max_power'] / (df['engine'] / 1000 + 0.001)

# 4. log_km
df['log_km'] = np.log1p(df['km_driven'])

# 5. dealer_first
df['dealer_first'] = ((df['owner'] == 'First Owner') & 
                      (df['seller_type'] == 'Dealer')).astype(int)

# Заполнение пропусков
medians = model_data['medians']
for col, median_val in medians.items():
    if col in df.columns:
        df[col] = df[col].fillna(median_val)

# Преобразование seats в int
df['seats'] = df['seats'].astype(int)

print("✓ Числовая предобработка завершена")
print(f"  - brand: {df['brand'].values[0]}")
print(f"  - brand_model: {df['brand_model'].values[0]}")
print(f"  - age: {df['age'].values[0]}")

# Категориальное кодирование
print("\n" + "="*60)
print("Категориальное кодирование...")

ohe = model_data['ohe']
cat_cols = model_data['cat_cols']
num_cols = model_data['num_cols']

# Создаём DataFrame с категориальными признаками
cat_data = pd.DataFrame()
for col in cat_cols:
    if col in df.columns:
        # Для seats сохраняем как int, для остальных - как строку
        if col == 'seats':
            cat_data[col] = df[col].astype(int)
        else:
            cat_data[col] = df[col].astype(str)
    else:
        # Если признак отсутствует
        if col == 'seats':
            cat_data[col] = 5  # Значение по умолчанию
        else:
            cat_data[col] = 'Unknown'
        print(f"  ⚠ Отсутствует признак: {col}, заменён на '{cat_data[col].values[0]}'")

print("Категориальные признаки:")
print(cat_data.to_dict('records')[0])

# Применяем OHE
X_cat_encoded = ohe.transform(cat_data)
cat_feature_names = ohe.get_feature_names_out(cat_cols)

print(f"✓ OHE применён, получено {len(cat_feature_names)} признаков")

# Создаём DataFrame с закодированными категориями
X_cat_df = pd.DataFrame(
    X_cat_encoded,
    columns=cat_feature_names,
    index=df.index
)

# Числовые признаки
X_num_df = pd.DataFrame()
for col in num_cols:
    if col in df.columns:
        X_num_df[col] = df[col]
    else:
        X_num_df[col] = 0.0
        print(f"  ⚠ Отсутствует признак: {col}, заменён на 0.0")

print(f"✓ Числовых признаков: {len(num_cols)}")

# Объединяем
X_all = pd.concat([X_num_df.reset_index(drop=True), 
                  X_cat_df.reset_index(drop=True)], axis=1)

print(f"✓ Всего признаков после объединения: {X_all.shape[1]}")

# Выбираем признаки в правильном порядке
feature_names = model_data['feature_names']
for f in feature_names:
    if f not in X_all.columns:
        X_all[f] = 0

X = X_all[feature_names].values

print(f"✓ Выбрано признаков для модели: {X.shape[1]}")

# Масштабирование
scaler = model_data.get('scaler')
if scaler is not None:
    X = scaler.transform(X)
    print("✓ Масштабирование применено")

# Предсказание
print("\n" + "="*60)
print("Предсказание...")

model = model_data['model']
prediction = model.predict(X)

print(f"Сырое предсказание (log): {prediction[0]:,.4f}")

# Обратное преобразование - модель обучена на log(price+1)
# ВСЕГДА применяем expm1
prediction = np.expm1(prediction)

print("\n" + "="*60)
print(f"🎉 РЕЗУЛЬТАТ: Предсказанная цена = ₹{prediction[0]:,.0f}")
print("="*60)
