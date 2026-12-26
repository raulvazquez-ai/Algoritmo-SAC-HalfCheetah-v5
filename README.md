# Soft Actor-Critic (SAC) en PyTorch — HalfCheetah-v5

Implementación de **Soft Actor-Critic** en PyTorch, entrenada en el entorno de control continuo **HalfCheetah-v5** (MuJoCo / Gymnasium).

> El código lo desarrollé siguiendo el curso **IA de próxima generación: Aprendizaje profundo por refuerzo en PyTorch IV** (https://www.udemy.com/course/deep-reinforcement-learning-sac-ppo-in-pytorch/) de **Udemy**, cuya implementación se basa en la estructura de [CleanRL](https://github.com/vwxyzjn/cleanrl). Este repositorio recoge mi versión, entrenamiento, depuración y evaluación, junto con lo que aprendí sobre cada componente del algoritmo.

Forma parte de mi formación en Deep Reinforcement Learning dentro de una **Beca de Colaboración** en **Universidad de Vigo**, centrada en la ayuda inteligente en la toma de decisiones mediante un gemelo digital oceanográfico.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/raulvazquez-ai/Algoritmo-SAC-HalfCheetah-v5/blob/main/sac_halfcheetah.ipynb)

<p align="center">
  <img src="assets/halfcheetah_sac.gif" width="500" alt="Política SAC entrenada en HalfCheetah-v5">
</p>

## Resultados

Con solo **50.000 pasos de interacción** con el entorno (los primeros 5.000 con acciones aleatorias para llenar el replay buffer), el agente pasa de una política aleatoria (retorno ≈ −250) a una política de carrera estable.

| Pasos de entorno | Warm-up aleatorio | Actualizaciones de gradiente | Retorno en evaluación (10 episodios) |
|---|---|---|---|
| 50.000 | 5.000 | ~45.000 | **4.543 ± 67** (mín. 4.448 · máx. 4.663) |

La evaluación usa la **política determinista** (`tanh(μ)` reescalada al rango de acciones) durante 10 episodios de 1.000 pasos. Resultado de una sola semilla.

<p align="center">
  <img src="assets/learning_curve.png" width="460" alt="Retorno por episodio durante el entrenamiento">
  <img src="assets/eval_returns_hist.png" width="460" alt="Distribución de retornos en evaluación">
</p>

*Izquierda: retorno por episodio de entrenamiento (cada episodio = 1.000 pasos; en naranja, media móvil exponencial). Derecha: distribución de los retornos en evaluación.*

## Detalles de implementación

- **Actor gaussiano con squashing `tanh`**: la red predice media y `log σ` (acotado a [−5, 2] mediante `tanh` y reescalado). Las acciones se muestrean con el truco de reparametrización (`rsample`) y el log-prob se corrige por el cambio de variable de la `tanh` y el reescalado al rango de acciones.
- **Clipped double-Q**: dos críticos independientes. El TD-target usa el mínimo de los dos críticos objetivo para reducir el sesgo de sobreestimación:
  `y = r + γ (1 − terminated) · [min(Q1', Q2')(s', a') − α log π(a'|s')]`
- **Target networks con actualización suave (Polyak)**, `τ = 0.005`, aplicada en cada paso de entrenamiento.
- **Ajuste automático de la entropía**: se aprende `log α` para que la entropía de la política se mantenga cerca del objetivo `H = −dim(A) = −6`.
- **Actualización retardada del actor**: los críticos se actualizan en cada paso; el actor y α cada 2 pasos (haciendo 2 actualizaciones seguidas para compensar).
- **Gestión correcta del fin de episodio**:
  - En el buffer solo se marca como `done` un `terminated` (fin real del episodio). Un `truncated` (límite de 1.000 pasos) **sí** hace bootstrap, porque el episodio no ha terminado de verdad.
  - Con el AutoReset en modo `SAME_STEP` de Gymnasium, `next_obs` ya es la observación del episodio siguiente; por eso se recupera la observación final real (`infos["final_obs"]`) antes de guardar la transición.
- **Warm-up**: los primeros 5.000 pasos usan acciones aleatorias uniformes para llenar el replay buffer antes de empezar a entrenar.

## Hiperparámetros

| Parámetro | Valor |
|---|---|
| Pasos totales | 50.000 |
| Pasos de warm-up (acciones aleatorias) | 5.000 |
| Factor de descuento γ | 0,99 |
| τ (Polyak) | 0,005 |
| Learning rate actor | 3e-4 |
| Learning rate críticos | 1e-3 |
| Learning rate α | 1e-3 |
| α inicial | 1,0 (`log α = 0`) |
| Entropía objetivo | −dim(A) = −6 |
| Batch size | 256 |
| Tamaño del replay buffer | 1.000.000 |
| Frecuencia de actualización del actor | cada 2 pasos |
| Arquitectura (actor y críticos) | MLP 256-256, ReLU |
| Rango de `log σ` | [−5, 2] |
| Optimizador | Adam |

## Estructura

```
├── sac_halfcheetah.ipynb   # Implementación, entrenamiento y evaluación
├── requirements.txt
└── assets/                 # Vídeo/GIF de la política y gráficas
```

## Cómo ejecutarlo

**En Colab (recomendado):** pulsa el botón "Open in Colab" y ejecuta todas las celdas. Con GPU, el entrenamiento de 50k pasos tarda unos [X] minutos.

**En local:**

```bash
git clone https://github.com/raulvazquez-ai/Algoritmo-SAC-HalfCheetah-v5.git
cd Algoritmo-SAC-HalfCheetah-v5
pip install -r requirements.txt
jupyter notebook sac_halfcheetah.ipynb
```

> Las celdas de `apt-get` y `MUJOCO_GL=egl` solo son necesarias en Colab, para grabar el vídeo sin pantalla.

## Dependencias principales

PyTorch · Gymnasium 1.2 (MuJoCo) · Stable-Baselines3 (solo para la clase `ReplayBuffer`) · NumPy · Matplotlib

## Referencias y créditos

- Haarnoja et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
- Haarnoja et al. (2018). *Soft Actor-Critic Algorithms and Applications*. [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)
- Fujimoto et al. (2018). *Addressing Function Approximation Error in Actor-Critic Methods* (clipped double-Q). [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
- Curso: [[Nombre del curso]]([enlace al curso]), de [[Autor / plataforma]]. El notebook se desarrolló siguiendo este curso.
- La estructura del código sigue la implementación de referencia de [CleanRL](https://github.com/vwxyzjn/cleanrl) (`sac_continuous_action.py`, licencia MIT).
- [Gymnasium — HalfCheetah-v5](https://gymnasium.farama.org/environments/mujoco/half_cheetah/)

## Próximos pasos

- [ ] Repetir con varias semillas y reportar media ± desviación típica
- [ ] Entrenamientos más largos (hasta 1M de pasos)
- [ ] Comparar con otros algoritmos (TD3, PPO)
- [ ] Aplicar a entornos más cercanos a las operaciones portuarias de carga y descarga

## Autor

Raúl Vázquez Arévalo · [LinkedIn](https://www.linkedin.com/in/raulvazquezarevalo)

## Licencia

MIT
