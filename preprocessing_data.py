import pandas as pd

# df = pd.read_csv('FMF_data2.csv')
#
# # 1. Первичные обращения 50+
# df['first_time_50plus'] = (
#     df['50-59y_males'] + df['50-59y_females']
#     + df['60-65y_males'] + df['60-65y_females']
#     + df['65+y_males'] + df['65+y_females']
# )
#
# # 2. Дети 0–17
# df['children_0_17'] = df['Registered 0-14y_Total'] + df['Registered 15-17y_Total']
#
# # 3. Сумма возрастных групп взрослых (для доли 50+)
# df['adults_age_sum'] = (
#     df['18-24y_males'] + df['18-24y_females']
#     + df['25-39y_males'] + df['25-39y_females']
#     + df['40-49y_males'] + df['40-49y_females']
#     + df['50-59y_males'] + df['50-59y_females']
#     + df['60-65y_males'] + df['60-65y_females']
#     + df['65+y_males'] + df['65+y_females']
# )
#
# # 4. Доля 50+ среди взрослых (по first time)
# df['share_50plus'] = df['first_time_50plus'] / df['adults_age_sum']
#
# # 5. Оценка всех обращённых 50+ (масштабируем на adults_Total)
# df['adults_50plus_est'] = (df['Registered adults_Total'] * df['share_50plus']).round(0).astype(int)
#
# # 6. Итог: 0–49 = (взрослые − 50+) + дети 0–17
# df['registered_0_49_B'] = (
#     df['Registered adults_Total'] - df['adults_50plus_est'] + df['children_0_17']
# ).astype(int)
#
# # ---- ПРИНТ ----
# result = df[[
#     'years',
#     'Registered_total',
#     'Registered adults_Total',
#     'children_0_17',
#     'first_time_50plus',
#     'adults_age_sum',
#     'share_50plus',
#     'adults_50plus_est',
#     'registered_0_49_B',
# ]].copy()
#
# result['share_50plus'] = result['share_50plus'].round(4)
#
# print(result.to_string(index=False))
#
# df = pd.read_csv('FMF_data2.csv')
#
# # 2. Считаем все промежуточные колонки
# df['first_time_50plus'] = (
#     df['50-59y_males'] + df['50-59y_females']
#     + df['60-65y_males'] + df['60-65y_females']
#     + df['65+y_males'] + df['65+y_females']
# )
#
# df['children_0_17'] = df['Registered 0-14y_Total'] + df['Registered 15-17y_Total']
#
# df['adults_age_sum'] = (
#     df['18-24y_males'] + df['18-24y_females']
#     + df['25-39y_males'] + df['25-39y_females']
#     + df['40-49y_males'] + df['40-49y_females']
#     + df['50-59y_males'] + df['50-59y_females']
#     + df['60-65y_males'] + df['60-65y_females']
#     + df['65+y_males'] + df['65+y_females']
# )
#
# df['share_50plus'] = df['first_time_50plus'] / df['adults_age_sum']
# df['adults_50plus_est'] = (df['Registered adults_Total'] * df['share_50plus']).round(0).astype(int)
#
# df['registered_0_49'] = (
#     df['Registered adults_Total'] - df['adults_50plus_est'] + df['children_0_17']
# ).astype(int)
#
# # 3. (Опционально) убираем промежуточные колонки, чтобы не засорять файл
# df = df.drop(columns=['first_time_50plus', 'children_0_17',
#                       'adults_age_sum', 'share_50plus', 'adults_50plus_est'])
#
# # 4. Сохраняем обратно
# df.to_csv('FMF_data2.csv', index=False, encoding='utf-8-sig')
#
# print("Готово. Колонка registered_0_49 добавлена в FMF_data2.csv")
# print(df[['years', 'Registered_total', 'registered_0_49']].to_string(index=False))
#
# check = pd.read_csv('FMF_data2.csv')
# print(check[['years', 'registered_0_49']].head())
# print(f"Колонок в файле: {len(check.columns)}")


y = pd.read_csv('scenario_1/yearly_median_1950_2125.csv')
x = pd.read_csv('FMF_data2.csv').rename(columns={'years': 'year'})

# Модель: доли от всего населения симуляции
y['model_affected_pct'] = y['total_affected_median'] / y['total_population_median'] * 100
y['model_diagnosed_pct'] = y['diagnosed_median'] / y['total_population_median'] * 100

# Реальность: доля зарегистрированных от всего населения
x['real_registered_pct'] = x['Registered_total'] / x['Total population_Total'] * 100

common = sorted(set(y['year']).intersection(set(x['year'])))
y_f = y[y['year'].isin(common)].sort_values('year').reset_index(drop=True)
x_f = x[x['year'].isin(common)].sort_values('year').reset_index(drop=True)

stat = pd.DataFrame({
    'year': y_f['year'].values,
    'model_affected_pct': y_f['model_affected_pct'].values,
    'model_diagnosed_pct': y_f['model_diagnosed_pct'].values,
    'real_registered_pct': x_f['real_registered_pct'].values,
})

# Главный результат: доля выявляемости
stat['detection_rate'] = stat['real_registered_pct'] / stat['model_affected_pct']
stat['underdiagnosis_pct'] = (1 - stat['detection_rate']) * 100

# Валидация модели: k = реал / модель_диаг
stat['k_validation'] = stat['real_registered_pct'] / stat['model_diagnosed_pct']

print(stat.round(4))

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 7))
plt.plot(stat['year'], stat['model_affected_pct'], 'r-', linewidth=3,
         label='Модель: истинно больные FMF (по Менделю)')
plt.plot(stat['year'], stat['real_registered_pct'], 'kD-', linewidth=3,
         label='Реальность: зарегистрированные МЗ РА')
plt.fill_between(stat['year'], stat['real_registered_pct'], stat['model_affected_pct'],
                 color='red', alpha=0.15, label='Недодиагностика (невыявленные)')
plt.title('Недодиагностика FMF в Армении: модель vs регистр МЗ РА')
plt.xlabel('Год')
plt.ylabel('Доля от населения, %')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('underdiagnosis.png', dpi=300, bbox_inches='tight')
plt.close()
# def fix_value(val):
#     if pd.isna(val) or val == '':
#         return 0.0
#
#     s = str(val).replace(',', '').replace('.', '').strip()
#
#     if not s:
#         return 0.0
#
#     if len(s) > 2 and 10 <= int(s[:2]) <= 50:
#         return float(s[:2] + '.' + s[2:])
#
#     return float(s[0] + '.' + s[1:])
#
#
# def process_demographics():
#     files = {
#         'birth_rate_full_1950_2125.csv': 'Predicted_birth_rate',
#         'death_rate_full_1950_2125.csv': 'Predicted_death_rate',
#         'fertility_rate_full_1950_2125.csv': 'Predicted_fertility_rate'
#     }
#
#     for file_name, col_name in files.items():
#         print(f"Обработка {file_name}...")
#
#
#         df = pd.read_csv(file_name, sep=';')
#
#
#         df[col_name] = df[col_name].apply(fix_value)
#
#
#         df[col_name] = pd.to_numeric(df[col_name], errors='coerce').astype(float)
#
#
#         new_name = 'fixed_' + file_name
#         df.to_csv(new_name, sep=';', index=False)
#         print(f"✅ Готово! Исправленный файл: {new_name}")
#
#
# files = [
#     'birth_rate_full_1950_2125.csv',
#     'death_rate_full_1950_2125.csv',
#     'fertility_rate_full_1950_2125.csv',
#     'age_structure_1950.csv',  # замените на реальное имя файла с percentage
#     'age_fertility_dist.csv'  # замените на реальное имя файла с fertility_rate
# ]
#
# for file in files:
#     # Загружаем файл (учитываем ваш разделитель ;)
#     df = pd.read_csv(file, sep=';')
#
#     # Находим целевой столбец (обычно это первый или второй)
#     # В ваших файлах это Predicted_..., percentage или fertility_rate
#     for col in df.columns:
#         if df[col].dtype == 'object' or df[col].dtype == 'str':
#             # 1. Убираем лишние пробелы по краям
#             df[col] = df[col].astype(str).str.strip()
#             # 2. Заменяем запятую на точку (если она там есть)
#             df[col] = df[col].str.replace(',', '.')
#             # 3. Превращаем в число. errors='coerce' превратит ошибки в NaN
#             df[col] = pd.to_numeric(df[col], errors='coerce')
#
#     print(f"--- Файл {file} обработан ---")
#     print(df.dtypes)
#     print("-" * 30)
#
#     # Чтобы сохранить изменения обратно в файлы, раскомментируйте строку ниже:
#     df.to_csv(file, sep=';', index=False)
#
# df = pd.read_csv('birth_rate_full_1950_2125.csv', sep=';')
# df_1 = pd.read_csv('death_rate_full_1950_2125.csv', sep=';')
# df_2 = pd.read_csv('fertility_rate_full_1950_2125.csv', sep=';')
# df_3 = pd.read_csv('age_structure_1950.csv', sep=';')
# df_4 = pd.read_csv('age_fertility_dist.csv', sep=';')
#
# # Выводим общую информацию
# df.info()
# df_1.info()
# df_2.info()
# df_3.info()
# df_4.info()
# # if __name__ == "__main__":
# #     process_demographics()