import streamlit as st
import pandas as pd
import pickle

st.title('Предсказание стоимости автомобиля')

with open('model.pickle', 'rb') as file:
    model_data = pickle.load(file)

model = model_data['model']
categories = model_data['categories']

# Анализ данных
st.header('Анализ данных')

df = pd.read_csv('cars.csv')

st.subheader('Зависимость цены от мощности двигателя')
st.scatter_chart(df, x='max_power', y='selling_price')

st.subheader('Медианная цена по типу коробки передач')
st.bar_chart(df.groupby('transmission')['selling_price'].median())

st.subheader('Медианная цена по году выпуска')
st.line_chart(df.groupby('year')['selling_price'].median())

# Коэффициенты модели
st.header('Коэффициенты модели')

weights = pd.Series(model.coef_, index=model_data['columns'])
st.bar_chart(weights)

# Предсказание цены
st.header('Введите характеристики автомобиля')

year = st.number_input('Год выпуска', 1983, 2020, 2015)
km_driven = st.number_input('Пробег, км', min_value=0, value=50000)
mileage = st.number_input('Км на единицу топлива', min_value=0.0, value=20.0)
engine = st.number_input('Объём двигателя, см³', min_value=1, value=1600)
max_power = st.number_input('Мощность двигателя', min_value=0.0, value=100.0)

fuel = st.selectbox('Топливо', categories['fuel'])
seller_type = st.selectbox('Тип продавца', categories['seller_type'])
transmission = st.selectbox('Коробка передач', categories['transmission'])
owner = st.selectbox('Владелец', categories['owner'])
seats = st.selectbox('Количество мест', categories['seats'])

if st.button('Рассчитать стоимость'):
    car = pd.DataFrame([{
        'year': year,
        'km_driven': km_driven,
        'mileage': mileage,
        'engine': engine,
        'max_power': max_power,
        'fuel': fuel,
        'seller_type': seller_type,
        'transmission': transmission,
        'owner': owner,
        'seats': seats
    }])

    for col in categories:
        car[col] = pd.Categorical(car[col], categories=categories[col])

    car = pd.get_dummies(car, drop_first=True, dtype=int)
    car = car.reindex(columns=model_data['columns'], fill_value=0)

    price = model.predict(car)[0]

    st.success(f'Предсказанная стоимость: {price:,.0f}')