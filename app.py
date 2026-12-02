import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from io import StringIO
import warnings

# Настройка для Python 3.11
warnings.filterwarnings('ignore')
plt.style.use('default')
plt.rcParams['figure.max_open_warning'] = 50

# Настройка страницы
st.set_page_config(
    page_title="🚗 Car Price Prediction",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Загрузка модели и данных
@st.cache_resource
def load_model():
    """Загрузка обученной модели из pickle файла"""
    try:
        with open('model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except Exception as e:
        st.error(f"Ошибка при загрузке модели: {e}")
        return None

@st.cache_data
def load_train_data():
    """Загрузка тренировочных данных для EDA"""
    try:
        df_train = pd.read_csv('https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv')
        return df_train
    except Exception as e:
        st.error(f"Ошибка при загрузке данных: {e}")
        return None

# Функция для предобработки данных (согласно ноутбуку)
def preprocess_data(df, is_train=False):
    """
    Предобработка данных как в обучающем ноутбуке:
    - Извлечение числовых значений из текстовых полей
    - Извлечение признаков из torque
    - Заполнение пропусков
    - Feature engineering
    """
    df = df.copy()
    
    # Удаление дубликатов (только для train)
    if is_train:
        df = df.drop_duplicates(keep='first')
    
    # Извлечение числовых значений из текстовых полей
    if 'mileage' in df.columns:
        df['mileage'] = df['mileage'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
    
    if 'engine' in df.columns:
        df['engine'] = df['engine'].astype(str).str.extract(r'(\d+)')[0].astype(float)
    
    if 'max_power' in df.columns:
        df['max_power'] = df['max_power'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
    
    # Извлечение torque и max_torque_rpm из столбца torque
    if 'torque' in df.columns:
        # Извлечение числового значения torque
        torque_values = df['torque'].astype(str).str.extract(r'(\d+\.?\d*)')[0].astype(float)
        
        # Конвертация из kgm в Nm (если указано kgm)
        is_kgm = df['torque'].astype(str).str.contains('kgm', case=False, na=False)
        torque_values = np.where(is_kgm, torque_values * 9.80665, torque_values)
        
        # Извлечение RPM
        rpm_values = df['torque'].astype(str).str.extract(r'@?\s*(\d+,?\d*)')[0]
        rpm_values = rpm_values.str.replace(',', '').astype(float)
        
        df['torque'] = torque_values
        df['max_torque_rpm'] = rpm_values
    
    # Заполнение пропусков медианами (используем глобальные медианы или из модели)
    numeric_columns = ['mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Преобразование seats в int (важно: ДО feature engineering)
    if 'seats' in df.columns:
        df['seats'] = df['seats'].astype(int)
    
    # Feature Engineering
    # 1. Извлечение марки (первое слово из name)
    if 'name' in df.columns:
        df['brand'] = df['name'].str.split().str[0].str.strip()

        # Извлечение модели (первые 2 слова)
        # Собираем первые два слова, если второе существует
        df['brand_model'] = (
            df['name'].str.split().str[0].fillna('') + ' ' + 
            df['name'].str.split().str[1].fillna('')
        ).str.strip()
        # Если второго слова нет, остаётся только марка
        df['brand_model'] = df['brand_model'].str.strip()
    
    # 2. Возраст автомобиля
    if 'year' in df.columns:
        current_year = 2020  # Предполагаемый год в датасете
        df['age'] = current_year - df['year']
        df['age_sq'] = df['age'] ** 2
    
    # 3. Удельная мощность (мощность на литр)
    if 'max_power' in df.columns and 'engine' in df.columns:
        df['power_per_liter'] = df['max_power'] / (df['engine'] / 1000 + 0.001)  # +0.001 для избежания деления на 0
    
    # 4. Логарифм пробега
    if 'km_driven' in df.columns:
        df['log_km'] = np.log1p(df['km_driven'])
    
    # 5. Флаг "первый владелец + дилер"
    if 'owner' in df.columns and 'seller_type' in df.columns:
        df['dealer_first'] = ((df['owner'] == 'First Owner') & 
                              (df['seller_type'] == 'Dealer')).astype(int)
    
    return df

# Функция для предсказания
def make_prediction(input_data, model_data):
    """
    Выполнение предсказания на основе входных данных
    """
    try:
        # Предобработка входных данных
        processed_data = preprocess_data(input_data, is_train=False)

        # Если модель - это словарь с моделью и скейлером
        if isinstance(model_data, dict):
            model = model_data.get('model')
            scaler = model_data.get('scaler')
            feature_names = model_data.get('feature_names', [])
            ohe = model_data.get('ohe')
            use_log_target = model_data.get('use_log_target', False)
            medians = model_data.get('medians', {})
            cat_cols = model_data.get('cat_cols', [])
            num_cols = model_data.get('num_cols', [])
            top_models = model_data.get('top_models', [])

            # Заполнение пропусков сохранёнными медианами
            for col, median_val in medians.items():
                if col in processed_data.columns:
                    processed_data[col] = processed_data[col].fillna(median_val)

            # Убедимся, что все нужные признаки есть
            # Проверим наличие brand_model и выполним фильтрацию по top_models
            if 'brand_model' in processed_data.columns and top_models:
                # Заменяем редкие модели на 'Other'
                processed_data['brand_model'] = processed_data['brand_model'].apply(
                    lambda x: x if x in top_models else 'Other'
                )

            # Применяем OHE для получения закодированных категориальных признаков
            if ohe is not None and cat_cols:
                # Создаём DataFrame с категориальными признаками
                cat_data = pd.DataFrame()

                for col in cat_cols:
                    if col in processed_data.columns:
                        # Для seats сохраняем как int, для остальных - как строку
                        if col == 'seats':
                            cat_data[col] = processed_data[col].astype(int)
                        else:
                            cat_data[col] = processed_data[col].astype(str)
                    else:
                        # Если признак отсутствует, добавляем пустое значение
                        if col == 'seats':
                            cat_data[col] = 5  # Значение по умолчанию
                        else:
                            cat_data[col] = 'Unknown'

                # Применяем OHE
                X_cat_encoded = ohe.transform(cat_data)

                # Получаем имена закодированных признаков
                cat_feature_names = ohe.get_feature_names_out(cat_cols)

                # Создаём DataFrame с закодированными категориями
                X_cat_df = pd.DataFrame(
                    X_cat_encoded,
                    columns=cat_feature_names,
                    index=processed_data.index
                )

                # Числовые признаки
                X_num_df = pd.DataFrame()
                for col in num_cols:
                    if col in processed_data.columns:
                        X_num_df[col] = processed_data[col]
                    else:
                        # Если признак отсутствует, добавляем ноль
                        X_num_df[col] = 0.0

                # Объединяем числовые и категориальные признаки
                X_all = pd.concat([X_num_df.reset_index(drop=True), 
                                  X_cat_df.reset_index(drop=True)], axis=1)

            else:
                # Только числовые признаки
                X_all = processed_data.select_dtypes(include=[np.number])

            # Теперь выбираем только те признаки, которые нужны модели
            # и в правильном порядке
            if feature_names:
                # Добавляем недостающие признаки как нули
                for f in feature_names:
                    if f not in X_all.columns:
                        X_all[f] = 0

                # Выбираем признаки в правильном порядке
                X = X_all[feature_names].values
            else:
                X = X_all.values

            # Масштабирование если есть скейлер
            if scaler is not None:
                X = scaler.transform(X)

            # Предсказание
            predictions = model.predict(X)

            # Обратное преобразование - модель обучена на log(price+1)
            # ВСЕГДА применяем expm1, так как модель обучалась на логарифмированном таргете
            predictions = np.expm1(predictions)

            return predictions
        else:
            # Модель - это просто модель sklearn
            X = processed_data.select_dtypes(include=[np.number])
            predictions = model_data.predict(X)
            return predictions

    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")
        import traceback
        st.error(traceback.format_exc())
        return None

# Остальной код остается неизменным...
# Просто скопируйте оставшуюся часть из исходного app.py

# Заголовок приложения
st.title("🚗 Предсказание цены автомобиля")
st.markdown("---")

# Боковая панель для навигации
with st.sidebar:
    st.header("Навигация")
    page = st.radio(
        "Выберите страницу:",
        ["📊 EDA и визуализация", "🔮 Предсказание цены", "⚖️ Веса модели"]
    )
    
    st.markdown("---")
    st.info("""
    **О проекте:**
    
    Приложение для предсказания стоимости подержанных автомобилей 
    на основе их характеристик.
    
    Используется модель Ridge регрессии с Feature Engineering.
    """)

# Страница 1: EDA и визуализация
if page == "📊 EDA и визуализация":
    st.header("📊 Разведочный анализ данных (EDA)")
    
    # Загрузка данных
    df_train = load_train_data()
    
    if df_train is not None:
        # Предобработка
        df_processed = preprocess_data(df_train, is_train=True)
        
        # Основная статистика
        st.subheader("📈 Основная статистика датасета")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Количество записей", f"{len(df_processed):,}")
        with col2:
            st.metric("Количество признаков", df_processed.shape[1])
        with col3:
            st.metric("Пропущенных значений", df_processed.isnull().sum().sum())
        with col4:
            if 'selling_price' in df_processed.columns:
                st.metric("Средняя цена", f"₹{df_processed['selling_price'].mean():,.0f}")
        
        st.markdown("---")
        
        # Визуализация распределения целевой переменной
        st.subheader("💰 Распределение цены продажи")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df_processed['selling_price'], bins=50, edgecolor='black')
            ax.set_xlabel('Цена продажи (₹)', fontsize=12)
            ax.set_ylabel('Частота', fontsize=12)
            ax.set_title('Распределение цены (оригинальное)', fontsize=14)
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        with col2:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(np.log1p(df_processed['selling_price']), bins=50, edgecolor='black', color='green')
            ax.set_xlabel('log(Цена продажи + 1)', fontsize=12)
            ax.set_ylabel('Частота', fontsize=12)
            ax.set_title('Распределение цены (логарифмическое)', fontsize=14)
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close()
        
        st.markdown("---")
        
        # Визуализация числовых признаков
        st.subheader("📊 Распределение ключевых признаков")
        
        # Выбор признаков для визуализации
        numeric_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
        numeric_features = [f for f in numeric_features if f in df_processed.columns]
        
        # Создание сетки графиков
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.ravel()
        
        for idx, feature in enumerate(numeric_features):
            if idx < len(axes):
                axes[idx].hist(df_processed[feature], bins=30, edgecolor='black')
                axes[idx].set_title(f'Распределение: {feature}', fontsize=12)
                axes[idx].set_xlabel(feature, fontsize=10)
                axes[idx].set_ylabel('Частота', fontsize=10)
                axes[idx].grid(alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        st.markdown("---")
        
        # Корреляционная матрица
        st.subheader("🔗 Корреляция признаков с ценой")
        
        # Выбор числовых признаков для корреляции
        correlation_features = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 
                               'torque', 'seats', 'selling_price']
        correlation_features = [f for f in correlation_features if f in df_processed.columns]
        
        if len(correlation_features) > 1:
            corr_matrix = df_processed[correlation_features].corr()
            
            fig, ax = plt.subplots(figsize=(12, 10))
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, linewidths=1, ax=ax)
            ax.set_title('Корреляционная матрица признаков', fontsize=14, pad=20)
            st.pyplot(fig)
            plt.close()
            
            # Топ корреляций с ценой
            if 'selling_price' in df_processed.columns:
                st.subheader("🎯 Топ-5 признаков по корреляции с ценой")
                price_corr = corr_matrix['selling_price'].drop('selling_price').abs().sort_values(ascending=False)
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    price_corr.head(5).plot(kind='barh', ax=ax, color='skyblue', edgecolor='black')
                    ax.set_xlabel('Абсолютное значение корреляции', fontsize=12)
                    ax.set_title('Топ-5 признаков по корреляции с ценой', fontsize=14)
                    ax.grid(axis='x', alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    st.dataframe(
                        price_corr.head(5).to_frame('Корреляция').style.format('{:.3f}')
                    )
        
        st.markdown("---")
        
        # Категориальные признаки
        st.subheader("🏷️ Категориальные признаки")
        
        categorical_features = ['fuel', 'seller_type', 'transmission', 'owner']
        categorical_features = [f for f in categorical_features if f in df_processed.columns]
        
        if categorical_features:
            cols = st.columns(2)
            
            for idx, feature in enumerate(categorical_features):
                with cols[idx % 2]:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    value_counts = df_processed[feature].value_counts()
                    value_counts.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
                    ax.set_title(f'Распределение: {feature}', fontsize=12)
                    ax.set_xlabel(feature, fontsize=10)
                    ax.set_ylabel('Количество', fontsize=10)
                    ax.grid(axis='y', alpha=0.3)
                    plt.xticks(rotation=45, ha='right')
                    st.pyplot(fig)
                    plt.close()
        
        st.markdown("---")
        
        # Scatter plots - зависимость цены от признаков
        st.subheader("📈 Зависимость цены от признаков")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'year' in df_processed.columns and 'selling_price' in df_processed.columns:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(df_processed['year'], df_processed['selling_price'], 
                          alpha=0.5, s=20, c='steelblue')
                ax.set_xlabel('Год выпуска', fontsize=12)
                ax.set_ylabel('Цена продажи (₹)', fontsize=12)
                ax.set_title('Цена vs Год выпуска', fontsize=14)
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
        
        with col2:
            if 'km_driven' in df_processed.columns and 'selling_price' in df_processed.columns:
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.scatter(df_processed['km_driven'], df_processed['selling_price'], 
                          alpha=0.5, s=20, c='coral')
                ax.set_xlabel('Пробег (км)', fontsize=12)
                ax.set_ylabel('Цена продажи (₹)', fontsize=12)
                ax.set_title('Цена vs Пробег', fontsize=14)
                ax.grid(alpha=0.3)
                st.pyplot(fig)
                plt.close()
        
        # Дополнительная статистика
        st.markdown("---")
        st.subheader("📋 Описательная статистика")
        st.dataframe(df_processed.describe().T.style.format('{:.2f}'))

# Страница 2: Предсказание цены
elif page == "🔮 Предсказание цены":
    st.header("🔮 Предсказание цены автомобиля")
    
    # Загрузка модели
    model_data = load_model()
    
    if model_data is not None:
        st.success("✅ Модель успешно загружена!")
        
        # Выбор способа ввода данных
        input_method = st.radio(
            "Выберите способ ввода данных:",
            ["📝 Ручной ввод", "📁 Загрузить CSV файл"]
        )
        
        if input_method == "📝 Ручной ввод":
            st.subheader("Введите характеристики автомобиля")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                name = st.text_input("Название (марка и модель)", "Maruti Swift Dzire VDI")
                year = st.number_input("Год выпуска", min_value=1990, max_value=2024, value=2014)
                km_driven = st.number_input("Пробег (км)", min_value=0, max_value=1000000, value=145500)
                fuel = st.selectbox("Тип топлива", ["Diesel", "Petrol", "CNG", "LPG", "Electric"])
            
            with col2:
                seller_type = st.selectbox("Тип продавца", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
                owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner", 
                                                  "Fourth & Above Owner", "Test Drive Car"])
            
            with col3:
                mileage = st.text_input("Расход топлива (kmpl)", "23.4 kmpl")
                engine = st.text_input("Объем двигателя (CC)", "1248 CC")
                max_power = st.text_input("Максимальная мощность (bhp)", "74 bhp")
                torque = st.text_input("Крутящий момент", "190Nm@ 2000rpm")
                seats = st.number_input("Количество мест", min_value=2, max_value=10, value=5)
            
            if st.button("🚀 Предсказать цену", type="primary"):
                # Создание DataFrame из введенных данных
                input_df = pd.DataFrame({
                    'name': [name],
                    'year': [year],
                    'km_driven': [km_driven],
                    'fuel': [fuel],
                    'seller_type': [seller_type],
                    'transmission': [transmission],
                    'owner': [owner],
                    'mileage': [mileage],
                    'engine': [engine],
                    'max_power': [max_power],
                    'torque': [torque],
                    'seats': [seats]
                })
                
                # Предсказание
                with st.spinner("Вычисление..."):
                    prediction = make_prediction(input_df, model_data)
                
                if prediction is not None:
                    st.success(f"### 💰 Предсказанная цена: ₹{prediction[0]:,.0f}")
                    
                    # Дополнительная информация
                    st.info(f"""
                    **Информация о предсказании:**
                    - Марка: {name.split()[0]}
                    - Год: {year}
                    - Пробег: {km_driven:,} км
                    - Тип топлива: {fuel}
                    - КПП: {transmission}
                    """)
        
        else:  # Загрузка CSV
            st.subheader("Загрузите CSV файл с данными")
            
            # Показать пример формата
            with st.expander("📋 Показать пример формата CSV"):
                example_df = pd.DataFrame({
                    'name': ['Maruti Swift Dzire VDI', 'Hyundai i20 Magna'],
                    'year': [2014, 2016],
                    'km_driven': [145500, 35000],
                    'fuel': ['Diesel', 'Petrol'],
                    'seller_type': ['Individual', 'Dealer'],
                    'transmission': ['Manual', 'Manual'],
                    'owner': ['First Owner', 'First Owner'],
                    'mileage': ['23.4 kmpl', '18.6 kmpl'],
                    'engine': ['1248 CC', '1197 CC'],
                    'max_power': ['74 bhp', '82 bhp'],
                    'torque': ['190Nm@ 2000rpm', '114Nm@ 4000rpm'],
                    'seats': [5, 5]
                })
                st.dataframe(example_df)
            
            uploaded_file = st.file_uploader("Выберите CSV файл", type=['csv'])
            
            if uploaded_file is not None:
                try:
                    # Чтение файла
                    input_df = pd.read_csv(uploaded_file)
                    
                    st.success(f"✅ Файл загружен! Найдено {len(input_df)} записей.")
                    
                    # Показать первые строки
                    with st.expander("👀 Показать загруженные данные"):
                        st.dataframe(input_df.head(10))
                    
                    if st.button("🚀 Предсказать цены", type="primary"):
                        with st.spinner("Вычисление предсказаний..."):
                            predictions = make_prediction(input_df, model_data)
                        
                        if predictions is not None:
                            # Добавление предсказаний к исходным данным
                            result_df = input_df.copy()
                            result_df['predicted_price'] = predictions
                            
                            st.success("✅ Предсказания завершены!")
                            
                            # Статистика
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Средняя цена", f"₹{predictions.mean():,.0f}")
                            with col2:
                                st.metric("Минимальная цена", f"₹{predictions.min():,.0f}")
                            with col3:
                                st.metric("Максимальная цена", f"₹{predictions.max():,.0f}")
                            
                            # Показать результаты
                            st.subheader("📊 Результаты предсказаний")
                            st.dataframe(
                                result_df.style.format({'predicted_price': '₹{:,.0f}'})
                            )
                            
                            # Скачать результаты
                            csv = result_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Скачать результаты (CSV)",
                                data=csv,
                                file_name="predictions.csv",
                                mime="text/csv"
                            )
                            
                            # Визуализация распределения предсказаний
                            st.subheader("📈 Распределение предсказанных цен")
                            fig, ax = plt.subplots(figsize=(10, 6))
                            ax.hist(predictions, bins=30, edgecolor='black', color='skyblue')
                            ax.set_xlabel('Предсказанная цена (₹)', fontsize=12)
                            ax.set_ylabel('Частота', fontsize=12)
                            ax.set_title('Распределение предсказанных цен', fontsize=14)
                            ax.grid(alpha=0.3)
                            st.pyplot(fig)
                            plt.close()
                
                except Exception as e:
                    st.error(f"Ошибка при чтении файла: {e}")
    else:
        st.error("❌ Не удалось загрузить модель. Убедитесь, что файл model.pkl существует.")

# Страница 3: Веса модели
elif page == "⚖️ Веса модели":
    st.header("⚖️ Веса (коэффициенты) модели")
    
    # Загрузка модели
    model_data = load_model()
    
    if model_data is not None:
        st.success("✅ Модель успешно загружена!")
        
        try:
            # Извлечение модели и признаков
            if isinstance(model_data, dict):
                model = model_data.get('model')
                feature_names = model_data.get('feature_names', [])
                ohe = model_data.get('ohe')
            else:
                model = model_data
                feature_names = []
                ohe = None
            
            # Получение коэффициентов
            if hasattr(model, 'coef_'):
                coefficients = model.coef_
                
                # Если есть OHE, получаем имена признаков
                if ohe is not None and hasattr(ohe, 'get_feature_names_out'):
                    try:
                        cat_feature_names = ohe.get_feature_names_out().tolist()
                        # Комбинируем с числовыми признаками
                        num_features = [f for f in feature_names if f not in 
                                      ['name', 'fuel', 'seller_type', 'transmission', 'owner']]
                        all_feature_names = num_features + cat_feature_names
                    except:
                        all_feature_names = [f"feature_{i}" for i in range(len(coefficients))]
                elif feature_names:
                    all_feature_names = feature_names
                else:
                    all_feature_names = [f"feature_{i}" for i in range(len(coefficients))]
                
                # Создание DataFrame с коэффициентами
                if len(all_feature_names) == len(coefficients):
                    coef_df = pd.DataFrame({
                        'Feature': all_feature_names,
                        'Coefficient': coefficients
                    })
                else:
                    # Если размерности не совпадают, используем индексы
                    coef_df = pd.DataFrame({
                        'Feature': [f"feature_{i}" for i in range(len(coefficients))],
                        'Coefficient': coefficients
                    })
                
                coef_df['Abs_Coefficient'] = coef_df['Coefficient'].abs()
                coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)
                
                # Информация о модели
                st.subheader("📊 Информация о модели")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Количество признаков", len(coefficients))
                with col2:
                    if hasattr(model, 'intercept_'):
                        st.metric("Intercept (свободный член)", f"{model.intercept_:,.2f}")
                with col3:
                    if hasattr(model, 'alpha'):
                        st.metric("Alpha (регуляризация)", f"{model.alpha:.4f}")
                
                st.markdown("---")
                
                # Топ-N признаков по важности
                st.subheader("🎯 Топ-20 наиболее важных признаков")
                
                top_n = min(20, len(coef_df))
                top_features = coef_df.head(top_n)
                
                # Визуализация
                fig, ax = plt.subplots(figsize=(12, 8))
                colors = ['red' if x < 0 else 'green' for x in top_features['Coefficient']]
                ax.barh(range(len(top_features)), top_features['Coefficient'], color=colors, edgecolor='black')
                ax.set_yticks(range(len(top_features)))
                ax.set_yticklabels(top_features['Feature'])
                ax.set_xlabel('Коэффициент', fontsize=12)
                ax.set_title(f'Топ-{top_n} признаков по абсолютному значению коэффициента', fontsize=14)
                ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
                # Легенда
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("🟢 **Положительное влияние** - увеличивает цену")
                with col2:
                    st.markdown("🔴 **Отрицательное влияние** - уменьшает цену")
                
                st.markdown("---")
                
                # Таблица всех коэффициентов
                st.subheader("📋 Все коэффициенты модели")
                
                # Фильтрация по важности
                min_coef = st.slider(
                    "Показать признаки с абсолютным коэффициентом больше:",
                    min_value=0.0,
                    max_value=float(coef_df['Abs_Coefficient'].max()),
                    value=0.0,
                    step=float(coef_df['Abs_Coefficient'].max() / 100)
                )
                
                filtered_coef = coef_df[coef_df['Abs_Coefficient'] >= min_coef]
                
                st.dataframe(
                    filtered_coef[['Feature', 'Coefficient', 'Abs_Coefficient']]
                    .style.format({'Coefficient': '{:.4f}', 'Abs_Coefficient': '{:.4f}'})
                    .background_gradient(subset=['Coefficient'], cmap='RdYlGn', vmin=-filtered_coef['Coefficient'].abs().max(), 
                                       vmax=filtered_coef['Coefficient'].abs().max()),
                    height=400
                )
                
                # Статистика коэффициентов
                st.markdown("---")
                st.subheader("📊 Статистика коэффициентов")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Среднее значение", f"{coef_df['Coefficient'].mean():.4f}")
                with col2:
                    st.metric("Медиана", f"{coef_df['Coefficient'].median():.4f}")
                with col3:
                    st.metric("Стд. отклонение", f"{coef_df['Coefficient'].std():.4f}")
                with col4:
                    st.metric("Нулевых коэф.", len(coef_df[coef_df['Coefficient'] == 0]))
                
                # Распределение коэффициентов
                st.subheader("📈 Распределение коэффициентов")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.hist(coef_df['Coefficient'], bins=50, edgecolor='black', color='steelblue')
                    ax.set_xlabel('Значение коэффициента', fontsize=12)
                    ax.set_ylabel('Частота', fontsize=12)
                    ax.set_title('Распределение коэффициентов', fontsize=14)
                    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Ноль')
                    ax.legend()
                    ax.grid(alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.hist(coef_df['Abs_Coefficient'], bins=50, edgecolor='black', color='coral')
                    ax.set_xlabel('Абсолютное значение коэффициента', fontsize=12)
                    ax.set_ylabel('Частота', fontsize=12)
                    ax.set_title('Распределение абсолютных значений', fontsize=14)
                    ax.grid(alpha=0.3)
                    st.pyplot(fig)
                    plt.close()
                
                # Скачать коэффициенты
                st.markdown("---")
                csv = coef_df.to_csv(index=False)
                st.download_button(
                    label="📥 Скачать все коэффициенты (CSV)",
                    data=csv,
                    file_name="model_coefficients.csv",
                    mime="text/csv"
                )
                
            else:
                st.warning("⚠️ Модель не имеет коэффициентов (возможно, это не линейная модель)")
                
        except Exception as e:
            st.error(f"Ошибка при визуализации весов модели: {e}")
            import traceback
            st.error(traceback.format_exc())
    else:
        st.error("❌ Не удалось загрузить модель. Убедитесь, что файл model.pkl существует.")

# Футер
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🚗 Car Price Prediction App | Powered by Streamlit</p>
    <p>Создано для HSE ML Course | 2024</p>
</div>
""", unsafe_allow_html=True)
