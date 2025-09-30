import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def main():
    print("Лабораторная работа №2. Вариант 2: y = cos(x1 + x2)")
    print("=" * 60)


    print("1. Генерация данных...")
    x1 = np.linspace(-2 * np.pi, 2 * np.pi, 450)
    x2 = np.linspace(-np.pi, np.pi, 450)

    X1, X2 = np.meshgrid(x1, x2)
    Y = np.cos(X1 + X2)

    x1_flat = X1.flatten()
    x2_flat = X2.flatten()
    y_flat = Y.flatten()

    df = pd.DataFrame({
        'x1': x1_flat,
        'x2': x2_flat,
        'y': y_flat
    })

    df.to_csv('function_data.csv', index=False)
    print("   Файл 'function_data.csv' успешно создан!")


    print("\n2. Чтение данных из файла...")
    df_read = pd.read_csv('function_data.csv')
    print(f"   Загружено {len(df_read)} строк данных")


    print("\n3. Построение 2D графиков...")
    plt.figure(figsize=(15, 5))


    constant_x2 = df_read['x2'].mean()
    df_constant_x2 = df_read[np.abs(df_read['x2'] - constant_x2) < 0.1]

    plt.subplot(1, 2, 1)
    plt.scatter(df_constant_x2['x1'], df_constant_x2['y'], alpha=0.6, color='blue')
    plt.title(f'y(x1) при x2 ≈ {constant_x2:.2f}')
    plt.xlabel('x1')
    plt.ylabel('y')
    plt.grid(True, alpha=0.3)


    constant_x1 = df_read['x1'].mean()
    df_constant_x1 = df_read[np.abs(df_read['x1'] - constant_x1) < 0.1]

    plt.subplot(1, 2, 2)
    plt.scatter(df_constant_x1['x2'], df_constant_x1['y'], alpha=0.6, color='red')
    plt.title(f'y(x2) при x1 ≈ {constant_x1:.2f}')
    plt.xlabel('x2')
    plt.ylabel('y')
    plt.grid(True, alpha=0.3)


    plt.tight_layout()
    plt.show()


    print("\n4. Статистические характеристики:")
    print("=" * 40)

    for column in ['x1', 'x2', 'y']:
        print(f"\n{column}:")
        print(f"  Среднее: {df_read[column].mean():.4f}")
        print(f"  Минимум: {df_read[column].min():.4f}")
        print(f"  Максимум: {df_read[column].max():.4f}")


    print("\n5. Фильтрация данных...")
    mean_x1 = df_read['x1'].mean()
    mean_x2 = df_read['x2'].mean()

    filtered_df = df_read[(df_read['x1'] < mean_x1) | (df_read['x2'] < mean_x2)]
    filtered_df.to_csv('filtered_data.csv', index=False)

    print(f"   Условие: x1 < {mean_x1:.4f} ИЛИ x2 < {mean_x2:.4f}")
    print(f"   Исходный размер: {df_read.shape}")
    print(f"   После фильтрации: {filtered_df.shape}")


    print("\n6. Построение 3D графика...")
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')


    sample_indices = np.random.choice(len(df_read), size=1000, replace=False)
    x1_sample = df_read.iloc[sample_indices]['x1']
    x2_sample = df_read.iloc[sample_indices]['x2']
    y_sample = df_read.iloc[sample_indices]['y']

    scatter = ax.scatter(x1_sample, x2_sample, y_sample,
                         c=y_sample, cmap='viridis', alpha=0.7)

    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_zlabel('y')
    ax.set_title('3D график: y = cos(x1 + x2)')

    plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20, label='y')
    plt.show()




if __name__ == "__main__":
    main()
