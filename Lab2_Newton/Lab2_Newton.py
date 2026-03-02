import numpy as np
import matplotlib.pyplot as plt
import csv
import os
import math

# Створюємо папку для результатів
if not os.path.exists('results'):
    os.makedirs('results')

# --- 1. ТЕОРЕТИЧНА ФУНКЦІЯ (приклад для розрахунку похибки) ---
def f_true(x):
    # Приклад: припускаємо, що залежність близька до n^2/2000 + n/500
    # В реальності тут має бути функція, яку ми інтерполюємо
    return (x**2) / 3000 + x/100

# --- 2. МЕТОДИ ІНТЕРПОЛЯЦІЇ ---
def get_divided_differences(x, y):
    n = len(y)
    coef = np.zeros([n, n])
    coef[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x[i+j] - x[i])
    return coef[0, :]

def newton_poly(x_nodes, y_nodes, x):
    coef = get_divided_differences(x_nodes, y_nodes)
    n = len(x_nodes)
    p = coef[0]
    w = 1.0
    for i in range(1, n):
        w *= (x - x_nodes[i-1])
        p += coef[i] * w
    return p

# --- 3. ПОБУДОВА ГРАФІКІВ ДЛЯ 5, 10, 20 ВУЗЛІВ ---
def run_research():
    # Інтервал завантаження (від 1000 до 16000 як у методичці)
    a, b = 1000, 16000
    n_counts = [5, 10, 20] # Кількість вузлів за завданням [cite: 162, 210-212]
    
    # Налаштування вікна графіків (3 рядки: графік, 3 рядки: похибка)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Дослідження інтерполяції Ньютона (Варіант 1)', fontsize=16)

    for i, n in enumerate(n_counts):
        # Генеруємо вузли (табуляція) [cite: 153]
        x_nodes = np.linspace(a, b, n)
        y_nodes = f_true(x_nodes)
        
        # Точки для гладкого графіка
        x_fine = np.linspace(a, b, 200)
        y_true = f_true(x_fine)
        y_newton = [newton_poly(x_nodes, y_nodes, xi) for xi in x_fine]
        
        # Обчислення похибки: epsilon(x) = |f(x) - Nn(x)| 
        error = np.abs(y_true - np.array(y_newton))

        # Графік інтерполяції
        axes[0, i].plot(x_fine, y_true, 'g--', label='Еталон f(x)', alpha=0.5)
        axes[0, i].plot(x_fine, y_newton, 'b-', label=f'Ньютон (n={n})')
        axes[0, i].scatter(x_nodes, y_nodes, color='red', s=20, label='Вузли')
        axes[0, i].set_title(f'Кількість вузлів: {n}')
        axes[0, i].legend()
        axes[0, i].grid(True)

        # Графік похибки [cite: 160]
        axes[1, i].plot(x_fine, error, 'r-', label='Похибка ε(x)')
        axes[1, i].set_title(f'Похибка для n={n}')
        axes[1, i].set_yscale('log') # Логарифмічна шкала для наочності
        axes[1, i].legend()
        axes[1, i].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('results/research_n5_10_20.png')
    plt.show()

# Запуск
if __name__ == "__main__":
    run_research()