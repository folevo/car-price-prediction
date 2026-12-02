#!/usr/bin/env python3
"""
Детальная оценка ДЗ по Car Price Prediction
"""

import json

# Загрузка ноутбука
with open('AI_HW1_Regression_with_inference_pro.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

def check_code_in_cells(search_terms, start_idx=0, end_idx=None):
    """Проверить наличие кода с определенными ключевыми словами"""
    if end_idx is None:
        end_idx = len(nb['cells'])
    
    found = []
    for i in range(start_idx, min(end_idx, len(nb['cells']))):
        cell = nb['cells'][i]
        if cell['cell_type'] == 'code':
            source = ''.join(cell.get('source', []))
            for term in search_terms:
                if term.lower() in source.lower():
                    found.append({
                        'index': i,
                        'term': term,
                        'snippet': source[:100].replace('\n', ' ')
                    })
    return found

# Проверка ключевых компонентов

print("="*80)
print("ПРОВЕРКА ВЫПОЛНЕНИЯ ЗАДАНИЙ")
print("="*80)

# 1. EDA - Обработка признаков
print("\n1. ОБРАБОТКА ПРИЗНАКОВ (mileage, engine, max_power, torque)")
print("-"*80)

mileage_code = check_code_in_cells(['mileage', 'str.extract', 'kmpl'])
engine_code = check_code_in_cells(['engine', 'CC'])
torque_code = check_code_in_cells(['torque', 'Nm', 'kgm'])

print(f"✓ Парсинг mileage: {'НАЙДЕН' if mileage_code else 'НЕ НАЙДЕН'}")
print(f"✓ Парсинг engine: {'НАЙДЕН' if engine_code else 'НЕ НАЙДЕН'}")
print(f"✓ Парсинг torque: {'НАЙДЕН' if torque_code else 'НЕ НАЙДЕН'}")

# 2. Удаление дубликатов
print("\n2. УДАЛЕНИЕ ДУБЛИКАТОВ")
print("-"*80)
dup_remove = check_code_in_cells(['drop_duplicates', 'duplicated'])
print(f"✓ Удаление дубликатов: {'НАЙДЕН' if dup_remove else 'НЕ НАЙДЕН'}")

# 3. Заполнение пропусков
print("\n3. ЗАПОЛНЕНИЕ ПРОПУСКОВ")
print("-"*80)
fillna_code = check_code_in_cells(['fillna', 'median'])
print(f"✓ Заполнение пропусков: {'НАЙДЕН' if fillna_code else 'НЕ НАЙДЕН'}")

# 4. Визуализации
print("\n4. ВИЗУАЛИЗАЦИИ")
print("-"*80)
viz_code = check_code_in_cells(['hist', 'boxplot', 'scatter', 'heatmap', 'barplot'])
print(f"✓ Визуализации найдены: {len(viz_code)} упоминаний")

# 5. Корреляции
print("\n5. АНАЛИЗ КОРРЕЛЯЦИЙ")
print("-"*80)
corr_code = check_code_in_cells(['corr()', 'correlation', 'phik'])
print(f"✓ Корреляции: {'НАЙДЕН' if corr_code else 'НЕ НАЙДЕН'}")

# 6. Модели
print("\n6. МОДЕЛИ МАШИННОГО ОБУЧЕНИЯ")
print("-"*80)
models = {
    'LinearRegression': check_code_in_cells(['LinearRegression']),
    'Lasso': check_code_in_cells(['Lasso']),
    'Ridge': check_code_in_cells(['Ridge']),
    'ElasticNet': check_code_in_cells(['ElasticNet']),
    'GridSearchCV': check_code_in_cells(['GridSearchCV'])
}
for model_name, found in models.items():
    print(f"✓ {model_name:20s}: {'✅ НАЙДЕН' if found else '❌ НЕ НАЙДЕН'}")

# 7. One-Hot Encoding
print("\n7. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ")
print("-"*80)
ohe_code = check_code_in_cells(['OneHotEncoder', 'get_dummies'])
print(f"✓ One-Hot Encoding: {'НАЙДЕН' if ohe_code else 'НЕ НАЙДЕН'}")

# 8. Feature Engineering
print("\n8. FEATURE ENGINEERING")
print("-"*80)
fe_features = {
    'age': check_code_in_cells(['age', '2020 - df[', 'year']),
    'log_transform': check_code_in_cells(['log1p', 'np.log']),
    'brand extraction': check_code_in_cells(['split().str[0]', 'name.str.split']),
    'interactions': check_code_in_cells(['power_per_liter', '/', 'engine'])
}
for feat, found in fe_features.items():
    print(f"✓ {feat:20s}: {'✅' if found else '❌'}")

# 9. Метрики
print("\n9. МЕТРИКИ И ВАЛИДАЦИЯ")
print("-"*80)
metrics = {
    'R2': check_code_in_cells(['r2_score']),
    'MSE': check_code_in_cells(['mean_squared_error', 'MSE']),
    'Business metric': check_code_in_cells(['abs(', '/ y_', '<= 0.1']),
    'LINEX': check_code_in_cells(['linex', 'exp(a * error)'])
}
for metric, found in metrics.items():
    print(f"✓ {metric:20s}: {'✅' if found else '❌'}")

# 10. Сохранение модели
print("\n10. СОХРАНЕНИЕ МОДЕЛИ")
print("-"*80)
save_code = check_code_in_cells(['pickle', 'dump', 'save'])
print(f"✓ Сохранение модели: {'✅ НАЙДЕН' if save_code else '❌ НЕ НАЙДЕН'}")

print("\n" + "="*80)
print("ОЦЕНКА ЗАВЕРШЕНА")
print("="*80)
