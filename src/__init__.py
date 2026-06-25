"""TFM C. elegans — modelo dinámico restringido por conectoma con capa peptidérgica.

Paquete raíz. Subpaquetes (ver especificacion_tfm_celegans.md, I.7):
    data/   pipeline de construcción de tensores (Fase 1)
    model/  ConnectomeGraph, DualGraphDynamics, CalciumObservation
    train/  bucles de entrenamiento
    eval/   métricas, splits, ablaciones
    synth/  generador del "gusano sintético" y prueba de recuperación de pesos
    viz/    figuras
    utils/  utilidades transversales (semillas, etc.)
"""
