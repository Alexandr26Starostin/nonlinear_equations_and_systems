import os
import numpy as np
import matplotlib.pyplot as plt
from fpdf import FPDF

plt.rcParams['axes.grid'] = True
plt.rcParams['font.size'] = 10

os.makedirs("answer", exist_ok=True)
os.makedirs("img", exist_ok=True)


def show_with_shortcuts(fig):
    """Позволяет закрывать окно графика по нажатию 'q' или 'Escape'."""
    def on_key(event):
        if event.key in ('q', 'escape'):
            plt.close(event.canvas.figure)

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()


# =====================================================================
# 1. ЧИСЛЕННЫЕ МЕТОДЫ ДЛЯ ОДНОГО УРАВНЕНИЯ f(x) = 0
# =====================================================================

def bisection(f, a, b, eps=1e-10, max_iter=1000):
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"На отрезке [{a}, {b}] нет смены знака!")
    history = []
    for k in range(1, max_iter + 1):
        c = 0.5 * (a + b)
        fc = f(c)
        err = abs(b - a) / 2.0
        history.append((k, c, abs(fc), err))
        if err < eps or abs(fc) < eps:
            return c, k, history
        if fa * fc < 0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b), max_iter, history


def simple_iteration_1d(f, phi, x0, eps=1e-10, max_iter=2000):
    history = []
    x = x0
    for k in range(1, max_iter + 1):
        x_next = phi(x)
        step = abs(x_next - x)
        res = abs(f(x_next))
        history.append((k, x_next, res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


def newton_1d(f, df, x0, eps=1e-10, max_iter=500):
    history = []
    x = x0
    for k in range(1, max_iter + 1):
        fx = f(x)
        dfx = df(x)
        if abs(dfx) < 1e-15:
            break
        x_next = x - fx / dfx
        step = abs(x_next - x)
        res = abs(f(x_next))
        history.append((k, x_next, res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


def mod_newton_1d(f, df, x0, eps=1e-10, max_iter=1000):
    history = []
    x = x0
    df0 = df(x0)
    for k in range(1, max_iter + 1):
        fx = f(x)
        x_next = x - fx / df0
        step = abs(x_next - x)
        res = abs(f(x_next))
        history.append((k, x_next, res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


# =====================================================================
# 2. ЧИСЛЕННЫЕ МЕТОДЫ ДЛЯ СИСТЕМ НЕЛИНЕЙНЫХ УРАВНЕНИЙ F(X) = 0
# =====================================================================

def simple_iteration_sys(F, Phi, x0, eps=1e-5, max_iter=5000):
    history = []
    x = np.array(x0, dtype=float)
    for k in range(1, max_iter + 1):
        x_next = np.array(Phi(x), dtype=float)
        step = np.linalg.norm(x_next - x, ord=np.inf)
        res = np.linalg.norm(F(x_next), ord=np.inf)
        history.append((k, x_next.copy(), res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


def newton_sys(F, J, x0, eps=1e-5, max_iter=500):
    history = []
    x = np.array(x0, dtype=float)
    for k in range(1, max_iter + 1):
        fx = np.array(F(x), dtype=float)
        jx = np.array(J(x), dtype=float)
        dx = np.linalg.solve(jx, -fx)
        x_next = x + dx
        step = np.linalg.norm(dx, ord=np.inf)
        res = np.linalg.norm(F(x_next), ord=np.inf)
        history.append((k, x_next.copy(), res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


def mod_newton_sys(F, J, x0, eps=1e-5, max_iter=1000):
    history = []
    x = np.array(x0, dtype=float)
    j0 = np.array(J(x0), dtype=float)
    for k in range(1, max_iter + 1):
        fx = np.array(F(x), dtype=float)
        dx = np.linalg.solve(j0, -fx)
        x_next = x + dx
        step = np.linalg.norm(dx, ord=np.inf)
        res = np.linalg.norm(F(x_next), ord=np.inf)
        history.append((k, x_next.copy(), res, step))
        if step < eps and res < eps:
            return x_next, k, history
        x = x_next
    return x, max_iter, history


# =====================================================================
# 3. РЕШЕНИЕ ЗАДАЧИ IV.12.3 (ВАРИАНТЫ и, л)
# =====================================================================

def solve_iv_12_3():
    eps = 1e-10

    # --- Уравнение и): x^2 - e^x / 5 = 0 ---
    f_i = lambda x: x**2 - np.exp(x) / 5.0
    df_i = lambda x: 2 * x - np.exp(x) / 5.0

    roots_i_cfg = [
        {"name": "Корень 1 (отрицательный)", "interval": (-1.0, 0.0), "x0": -0.4, "lam": -0.8},
        {"name": "Корень 2 (малый положит.)", "interval": (0.2, 1.0), "x0": 0.6, "lam": 1.0},
        {"name": "Корень 3 (большой положит.)", "interval": (4.0, 5.2), "x0": 4.7, "lam": -0.07},
    ]

    out_i = [
        "ЗАДАЧА IV.12.3 (и): x^2 - e^x / 5 = 0",
        f"Точность вычислений: eps = {eps}",
        "=" * 65 + "\n"
    ]

    all_histories_i = {}

    for idx, cfg in enumerate(roots_i_cfg, 1):
        a, b = cfg["interval"]
        x0 = cfg["x0"]
        lam = cfg["lam"]
        phi = lambda x, l=lam: x - l * f_i(x)

        r_bis, it_bis, h_bis = bisection(f_i, a, b, eps)
        r_mpi, it_mpi, h_mpi = simple_iteration_1d(f_i, phi, x0, eps)
        r_new, it_new, h_new = newton_1d(f_i, df_i, x0, eps)
        r_mnew, it_mnew, h_mnew = mod_newton_1d(f_i, df_i, x0, eps)

        out_i.append(f"{cfg['name']} на отрезке [{a}, {b}], x0 = {x0}:")
        out_i.append(f"  0. Половинное деление:       x = {r_bis:.12f} (итераций: {it_bis})")
        out_i.append(f"  1. Простая итерация (МПИ):   x = {r_mpi:.12f} (итераций: {it_mpi})")
        out_i.append(f"  2. Метод Ньютона:            x = {r_new:.12f} (итераций: {it_new})")
        out_i.append(f"  3. Модиф. метод Ньютона:     x = {r_mnew:.12f} (итераций: {it_mnew})\n")

        if idx == 2:
            all_histories_i = {
                "Половинное деление": h_bis,
                "Простая итерация": h_mpi,
                "Метод Ньютона": h_new,
                "Модиф. Ньютон": h_mnew,
            }

    with open("answer/IV_12_3_i_answer.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out_i))

    # --- Уравнение л): x * 2^x - 1 = 0 ---
    f_l = lambda x: x * (2.0**x) - 1.0
    df_l = lambda x: (2.0**x) * (1.0 + x * np.log(2.0))
    phi_l = lambda x: 2.0**(-x)

    a_l, b_l, x0_l = 0.0, 1.0, 0.6
    r_bis_l, it_bis_l, h_bis_l = bisection(f_l, a_l, b_l, eps)
    r_mpi_l, it_mpi_l, h_mpi_l = simple_iteration_1d(f_l, phi_l, x0_l, eps)
    r_new_l, it_new_l, h_new_l = newton_1d(f_l, df_l, x0_l, eps)
    r_mnew_l, it_mnew_l, h_mnew_l = mod_newton_1d(f_l, df_l, x0_l, eps)

    out_l = [
        "ЗАДАЧА IV.12.3 (л): x * 2^x = 1",
        f"Точность вычислений: eps = {eps}",
        "=" * 65,
        f"Единственный корень на отрезке [{a_l}, {b_l}], начальное приближение x0 = {x0_l}:",
        f"  0. Половинное деление:       x = {r_bis_l:.12f} (итераций: {it_bis_l})",
        f"  1. Простая итерация (МПИ):   x = {r_mpi_l:.12f} (итераций: {it_mpi_l})",
        f"  2. Метод Ньютона:            x = {r_new_l:.12f} (итераций: {it_new_l})",
        f"  3. Модиф. метод Ньютона:     x = {r_mnew_l:.12f} (итераций: {it_mnew_l})",
    ]

    with open("answer/IV_12_3_l_answer.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out_l))

    # --- Графики для IV.12.3 ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Задача IV.12.3: Отделение корней и сравнение скорости сходимости методов", fontsize=13, fontweight="bold")

    xs_i = np.linspace(-1.2, 5.3, 500)
    axes[0, 0].plot(xs_i, f_i(xs_i), label=r"$f(x) = x^2 - e^x/5$", color="navy")
    axes[0, 0].axhline(0, color="black", lw=1)
    for cfg in roots_i_cfg:
        r, _, _ = newton_1d(f_i, df_i, cfg["x0"], eps)
        axes[0, 0].scatter([r], [0], color="red", zorder=5)
        axes[0, 0].annotate(f"{r:.3f}", (r, 0), textcoords="offset points", xytext=(0, 8), ha="center")
    axes[0, 0].set_title("IV.12.3 (и): Локализация 3-х корней")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("f(x)")
    axes[0, 0].legend()

    for name, hist in all_histories_i.items():
        iters = [h[0] for h in hist]
        res = [max(h[2], 1e-16) for h in hist]
        axes[0, 1].semilogy(iters, res, marker="o", markersize=3, label=name)
    axes[0, 1].set_title("IV.12.3 (и): Скорость убывания невязки |f(x_k)| (корень ~0.605)")
    axes[0, 1].set_xlabel("Номер итерации k")
    axes[0, 1].set_ylabel("Невязка |f(x_k)| (лог. шкала)")
    axes[0, 1].legend()

    xs_l = np.linspace(-0.5, 1.5, 400)
    axes[1, 0].plot(xs_l, f_l(xs_l), label=r"$f(x) = x \cdot 2^x - 1$", color="darkgreen")
    axes[1, 0].axhline(0, color="black", lw=1)
    axes[1, 0].scatter([r_new_l], [0], color="red", zorder=5)
    axes[1, 0].annotate(f"{r_new_l:.4f}", (r_new_l, 0), textcoords="offset points", xytext=(0, 8), ha="center")
    axes[1, 0].set_title("IV.12.3 (л): Локализация единственного корня")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("f(x)")
    axes[1, 0].legend()

    hist_l_dict = {
        "Половинное деление": h_bis_l,
        "Простая итерация": h_mpi_l,
        "Метод Ньютона": h_new_l,
        "Модиф. Ньютон": h_mnew_l,
    }
    for name, hist in hist_l_dict.items():
        iters = [h[0] for h in hist]
        res = [max(h[2], 1e-16) for h in hist]
        axes[1, 1].semilogy(iters, res, marker="o", markersize=3, label=name)
    axes[1, 1].set_title("IV.12.3 (л): Сравнение сходимости методов")
    axes[1, 1].set_xlabel("Номер итерации k")
    axes[1, 1].set_ylabel("Невязка |f(x_k)| (лог. шкала)")
    axes[1, 1].legend()

    plt.tight_layout()
    fig.savefig("img/IV_12_3_roots_and_convergence_analysis.png", dpi=200)
    show_with_shortcuts(fig)


# =====================================================================
# 4. РЕШЕНИЕ ЗАДАЧИ IV.12.4 (ВАРИАНТ в)
# =====================================================================

def solve_iv_12_4():
    eps = 1e-3

    def F(v):
        x, y = v
        return [
            np.cos(x - 1.0) + y - 0.5,
            x - np.cos(y) - 3.0
        ]

    def J(v):
        x, y = v
        return [
            [-np.sin(x - 1.0), 1.0],
            [1.0, np.sin(y)]
        ]

    def Phi(v):
        x, y = v
        x_new = 3.0 + np.cos(y)
        y_new = 0.5 - np.cos(x_new - 1.0)
        return [x_new, y_new]

    x0 = [3.3, 1.2]
    sol_mpi, it_mpi, h_mpi = simple_iteration_sys(F, Phi, x0, eps)
    sol_new, it_new, h_new = newton_sys(F, J, x0, eps)
    sol_mnew, it_mnew, h_mnew = mod_newton_sys(F, J, x0, eps)

    out = [
        "ЗАДАЧА IV.12.4 (в): Система нелинейных уравнений",
        "  cos(x - 1) + y = 0.5",
        "  x - cos(y) = 3",
        f"Требуемая точность: eps = {eps}",
        "Примечание: Метод половинного деления не применим к системам в R^2.",
        "=" * 65,
        f"Начальное приближение: x0 = {x0[0]}, y0 = {x0[1]}",
        f"  1. Простая итерация (Зейдель/МПИ): x = {sol_mpi[0]:.6f}, y = {sol_mpi[1]:.6f} (итераций: {it_mpi})",
        f"  2. Метод Ньютона:                  x = {sol_new[0]:.6f}, y = {sol_new[1]:.6f} (итераций: {it_new})",
        f"  3. Модиф. метод Ньютона:           x = {sol_mnew[0]:.6f}, y = {sol_mnew[1]:.6f} (итераций: {it_mnew})",
    ]

    with open("answer/IV_12_4_v_answer.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))

    # --- Графики для IV.12.4 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Задача IV.12.4 (в): Геометрическая локализация и сходимость", fontsize=13, fontweight="bold")

    xs = np.linspace(1.5, 4.5, 400)
    ys = np.linspace(-1.0, 2.5, 400)
    axes[0].plot(xs, 0.5 - np.cos(xs - 1.0), label=r"$y = 0.5 - \cos(x - 1)$", color="blue")
    axes[0].plot(3.0 + np.cos(ys), ys, label=r"$x = 3 + \cos(y)$", color="green")
    axes[0].scatter([sol_new[0]], [sol_new[1]], color="red", s=60, zorder=5,
                    label=f"Корень ({sol_new[0]:.3f}, {sol_new[1]:.3f})")
    axes[0].set_title("Пересечение кривых (локализовано 1 решение)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend()

    for name, hist in [("Простая итерация", h_mpi), ("Метод Ньютона", h_new), ("Модиф. Ньютон", h_mnew)]:
        iters = [h[0] for h in hist]
        res = [max(h[2], 1e-16) for h in hist]
        axes[1].semilogy(iters, res, marker="o", label=name)
    axes[1].axhline(eps, color="red", linestyle="--", label=f"Порог точности eps={eps}")
    axes[1].set_title("Убывание нормы невязки ||F(X_k)||")
    axes[1].set_xlabel("Номер итерации k")
    axes[1].set_ylabel("||F(X_k)||_inf (лог. шкала)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig("img/IV_12_4_v_curves_and_convergence.png", dpi=200)
    show_with_shortcuts(fig)


# =====================================================================
# 5. РЕШЕНИЕ ЗАДАЧИ IV.12.6 (ВАРИАНТ а - ВСЕ ТОЧКИ ПЕРЕСЕЧЕНИЯ)
# =====================================================================

def solve_iv_12_6():
    eps = 1e-5

    def F(v):
        x, y = v
        return [
            2.0 * x**2 - x * y - 5.0 * x + 1.0,
            x + 3.0 * np.log10(x) - y**2
        ]

    def J(v):
        x, y = v
        return [
            [4.0 * x - y - 5.0, -x],
            [1.0 + 3.0 / (x * np.log(10.0)), -2.0 * y]
        ]

    roots_cfg = [
        {"name": "Точка пересечения №1", "x0": [1.4, -0.8]},
        {"name": "Точка пересечения №2", "x0": [3.5, 2.3]},
    ]

    out = [
        "ЗАДАЧА IV.12.6 (а): Найти ВСЕ точки пересечения линий",
        "  2x^2 - xy - 5x + 1 = 0",
        "  x + 3*lg(x) - y^2 = 0  (ОДЗ: x > 0)",
        f"Требуемая точность: eps = {eps}",
        "=" * 65 + "\n"
    ]

    histories_for_plot = []

    for cfg in roots_cfg:
        x0 = np.array(cfg["x0"], dtype=float)
        J0_inv = np.linalg.inv(J(x0))
        Phi = lambda v, invJ=J0_inv: v - invJ @ np.array(F(v))

        sol_mpi, it_mpi, h_mpi = simple_iteration_sys(F, Phi, x0, eps)
        sol_new, it_new, h_new = newton_sys(F, J, x0, eps)
        sol_mnew, it_mnew, h_mnew = mod_newton_sys(F, J, x0, eps)

        out.append(f"{cfg['name']} (начальное приближение x0={x0[0]}, y0={x0[1]}):")
        out.append(f"  1. Простая итерация (предобусл. МПИ): x = {sol_mpi[0]:.8f}, y = {sol_mpi[1]:.8f} (итераций: {it_mpi})")
        out.append(f"  2. Метод Ньютона:                     x = {sol_new[0]:.8f}, y = {sol_new[1]:.8f} (итераций: {it_new})")
        out.append(f"  3. Модиф. метод Ньютона:              x = {sol_mnew[0]:.8f}, y = {sol_mnew[1]:.8f} (итераций: {it_mnew})\n")

        histories_for_plot.append((cfg["name"], sol_new, h_new, h_mnew))

    with open("answer/IV_12_6_a_answer.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(out))

    # --- Графики для IV.12.6 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Задача IV.12.6 (а): Все точки пересечения и анализ сходимости", fontsize=13, fontweight="bold")

    xs = np.linspace(0.2, 4.5, 600)
    y_curve1 = (2.0 * xs**2 - 5.0 * xs + 1.0) / xs
    axes[0].plot(xs, y_curve1, label=r"$y = \frac{2x^2 - 5x + 1}{x}$", color="purple")

    xs_pos = xs[xs + 3.0 * np.log10(xs) >= 0]
    y_curve2 = np.sqrt(xs_pos + 3.0 * np.log10(xs_pos))
    axes[0].plot(xs_pos, y_curve2, label=r"$y = \pm\sqrt{x + 3\lg x}$", color="darkorange")
    axes[0].plot(xs_pos, -y_curve2, color="darkorange")

    for name, sol, _, _ in histories_for_plot:
        axes[0].scatter([sol[0]], [sol[1]], color="red", s=65, zorder=5)
        axes[0].annotate(f"({sol[0]:.3f}; {sol[1]:.3f})", (sol[0], sol[1]),
                         textcoords="offset points", xytext=(8, -10), fontweight="bold")

    axes[0].set_ylim(-3.5, 4.0)
    axes[0].set_title("Локализация 2-х точек пересечения (x > 0)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend()

    for name, _, h_new, h_mnew in histories_for_plot:
        axes[1].semilogy([h[0] for h in h_new], [max(h[2], 1e-16) for h in h_new],
                         marker="o", label=f"Ньютон ({name})")
        axes[1].semilogy([h[0] for h in h_mnew], [max(h[2], 1e-16) for h in h_mnew],
                         marker="s", linestyle="--", label=f"Модиф. Ньютон ({name})")

    axes[1].axhline(eps, color="red", linestyle=":", label=f"Точность eps={eps}")
    axes[1].set_title("Сравнение квадратичной и линейной сходимости")
    axes[1].set_xlabel("Номер итерации k")
    axes[1].set_ylabel("||F(X_k)||_inf (лог. шкала)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig("img/IV_12_6_a_all_intersections_analysis.png", dpi=200)
    show_with_shortcuts(fig)


# =====================================================================
# 6. ГЕНЕРАЦИЯ PDF С ОБЪЯСНЕНИЕМ ВСЕХ МЕТОДОВ
# =====================================================================

def generate_theory_pdf():
    pdf = FPDF()
    pdf.add_page()

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:\\Windows\\Fonts\\arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf"
    ]
    font_loaded = False
    for path in font_paths:
        if os.path.exists(path):
            pdf.add_font("CustomFont", "", path, uni=True)
            pdf.set_font("CustomFont", size=11)
            font_loaded = True
            break

    if not font_loaded:
        print("Внимание: кириллический TTF шрифт не найден, PDF может отобразиться некорректно.")
        pdf.set_font("Helvetica", size=11)

    def add_section(title, body):
        pdf.set_font_size(13)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font_size(10.5)
        pdf.multi_cell(0, 6, body)
        pdf.ln(3)

    pdf.set_font_size(16)
    pdf.cell(0, 12, "Краткая теория: Численные методы решения нелинейных уравнений", ln=True, align="C")
    pdf.ln(4)

    add_section(
        "0. Метод половинного деления (Дихотомия)",
        "Суть метода: Если непрерывная функция f(x) на концах отрезка [a, b] принимает значения разных знаков "
        "(f(a)*f(b) < 0), то внутри отрезка есть хотя бы один корень.\n"
        "Алгоритм: На каждом шаге отрезок делится пополам точкой c = (a + b) / 2. Выбирается та половина, "
        "на концах которой сохраняется разный знак функции.\n"
        "Плюсы: Абсолютная надежность (сходится всегда), не требует вычисления производных.\n"
        "Минусы: Медленная линейная сходимость (погрешность уменьшается в 2 раза за шаг), "
        "неприменим для систем уравнений и корней четной кратности."
    )

    add_section(
        "1. Метод простой итерации (МПИ)",
        "Суть метода: Уравнение f(x) = 0 приводится к эквивалентному виду x = phi(x) (или X = Phi(X) для систем). "
        "Итерационный процесс строится по формуле: x_{k+1} = phi(x_k).\n"
        "Условие сходимости: Отображение phi(x) должно быть сжимающим в окрестности корня: |phi'(x)| <= q < 1 "
        "(для систем: норма матрицы Якоби ||Phi'(X)|| <= q < 1). Часто используется релаксация: phi(x) = x - lambda * f(x).\n"
        "Плюсы: Простая реализация, легко обобщается на системы уравнений любого размера.\n"
        "Минусы: Линейная скорость сходимости; требуется аккуратный подбор сжимающей функции phi(x)."
    )

    add_section(
        "2. Метод Ньютона (Метод касательных)",
        "Суть метода: На каждом шаге функция заменяется касательной в текущей точке x_k, и за следующее приближение "
        "берется точка пересечения касательной с осью Ox.\n"
        "Формула (1D): x_{k+1} = x_k - f(x_k) / f'(x_k).\n"
        "Формула (Системы): X_{k+1} = X_k - J(X_k)^(-1) * F(X_k), где J(X) — матрица Якоби.\n"
        "Плюсы: Сверхбыстрая квадратичная сходимость (число верных знаков удваивается на каждой итерации).\n"
        "Минусы: Требует вычисления и обращения матрицы Якоби на каждом шаге; чувствителен к выбору начального приближения."
    )

    add_section(
        "3. Модифицированный метод Ньютона",
        "Суть метода: Чтобы не пересчитывать производную (или не обращать матрицу Якоби) на каждой итерации, "
        "она фиксируется в начальной точке x_0.\n"
        "Формула: X_{k+1} = X_k - J(X_0)^(-1) * F(X_k).\n"
        "Плюсы: Существенно экономит вычислительные ресурсы на каждой итерации (особенно для больших систем).\n"
        "Минусы: Скорость сходимости снижается с квадратичной до линейной, поэтому требуется больше итераций."
    )

    pdf.output("answer/Methods_Explanation.pdf")
    print("PDF с объяснением методов сохранен: answer/Methods_Explanation.pdf")


if __name__ == "__main__":
    print("Запуск вычислений... (Нажмите 'q' или 'Esc' на окне графика, чтобы перейти к следующему)")
    solve_iv_12_3()
    solve_iv_12_4()
    solve_iv_12_6()
    generate_theory_pdf()
    print("Готово! Все ответы записаны в папку 'answer/', графики — в папку 'img/'.")
