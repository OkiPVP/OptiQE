# Inicio rápido

Diez minutos desde abrir OptiQE hasta una eficiencia de colección con su barra de
error. Todo lo que hay aquí está completo en la pestaña Documentación; esta
página es el camino a través de ella.

**Básico o Avanzado.** El selector a la derecha de la barra de herramientas
empieza en Básico en el primer arranque: las pestañas y los controles que usa
esta página, con los valores por defecto documentados para el resto. Avanzado
lo muestra todo; la pestaña Documentación dice qué contiene cada modo.

No hay nada que instalar. `OptiQE-<version>.exe` funciona por sí solo y no escribe nada
fuera de la carpeta donde usted lo guarde.

---

## 1. Construya el apilamiento

**Apilamiento óptico → Definición del apilamiento.** La tabla es el dispositivo,
primero la capa frontal.

- **Añadir capa** pone una fila debajo de la seleccionada, **Eliminar** la
  quita.
- Elija un material en cada fila. La columna `Datos` califica las constantes
  ópticas de ese material: de `Excellent` a `Bad` en consistencia
  Kramers-Kronig, y una advertencia si el conjunto de datos se aplana por debajo
  de su propio borde de absorción. Una capa marcada como `held` se está usando
  más allá del rango sobre el que fue medida.
- Escriba un espesor en nm, como número entero. Los dos extremos del
  apilamiento son semiinfinitos, así que sus celdas de espesor están
  deshabilitadas.
- Marque el absorbedor con el botón **Activa**. Todo lo que viene después, la
  fotocorriente, T_f y el análisis de IQE entero, se calcula para esa capa.
- Una capa frontal o posterior cuyo material esté en el estante **Ambiente,
  vidrio y sustratos** se trata como una lámina incoherente, y su fila pide un
  espesor en mm y no en nm. El aire es la excepción: el ambiente no tiene otro
  lado. Una ventana en medio del apilamiento se sigue resolviendo de forma
  coherente, y su fila lo dice.
- Un apilamiento puede nombrar su propio ambiente, como Aire / Vidrio / ... /
  Aire. El aire de delante es el medio en el que el cálculo ya está, así que el
  cálculo empieza en el vidrio y se salta esa fila. La línea bajo la tabla dice
  cuáles son, y **Ordenar tabla** las quita sin cambiar el resultado.

Pulse **Calcular R / T / A**. R, T y la absortancia por capa aparecen a la derecha.

**Si todavía no tiene nada propio**, pulse **Abrir ejemplo** en la barra de
herramientas. Carga una celda de perovskita sintética sobre vidrio junto con su
EQE y su reflectancia. Su eficiencia de colección fue impuesta, así que el número
que devuelve el análisis en la sección 4 puede compararse con el que se introdujo.

---

## 2. Lea lo que cuesta la óptica

**Funcionamiento solar.** El mismo cálculo, puesto en
corriente.

- **J_SC,max** por capa, frente al espectro elegido en la barra de herramientas.
  Es un techo óptico: supone que se colecta cada fotón absorbido.
- **Balance de pérdidas...** detalla adónde fue la corriente incidente, como una
  cascada: reflejada, absorbida parásitamente capa por capa, transmitida, y lo
  que queda en el absorbedor.
- **Barrido de espesor**, abajo, recorre uno o dos espesores de capa y señala el
  máximo.

---

## 3. Cargue las mediciones

**Análisis de IQE → Añadir archivos de EQE...**

- Un `.log` de instrumento lleva juntas la EQE y la reflectancia medida, que es
  el caso preferible: las dos mitades describen entonces la misma medición.
- Cualquier otro archivo delimitado (`.csv`, `.dat`, `.txt`, `.tsv`, `.asc`) abre
  un elegidor de columnas. Las unidades se detectan y se muestran como casillas
  en vez de suponerse: mire la vista previa, que muestra los números
  **convertidos**.
- **Asociar R a los seleccionados...** y **Asociar T a los seleccionados...** dan
  a un dispositivo una reflectancia o una transmitancia medidas en otro
  instrumento.
- Diga cómo se midió cada espectro, hemisférica o especular, en los dos
  selectores que hay bajo los botones. Cambia la respuesta en cuanto una interfaz
  rugosa dispersa luz.

La gráfica junto a la lista muestra todo lo cargado, como fracciones. Si una
curva no está donde la espera, el archivo no se leyó como usted cree.

---

## 4. Ejecute el análisis

Pulse **Ejecutar análisis**, en la barra bajo la página. La página se desplaza
hasta los resultados.

Para cada dispositivo la herramienta ajusta el espesor del absorbedor a la
reflectancia de ese mismo dispositivo, forma la IQE y busca las ventanas de
ajuste. La tabla de resultados da, por dispositivo:

| Columna | Qué es |
|---|---|
| fC(0) α⁻¹ | eficiencia de colección en la cara iluminada, extrapolada frente a α⁻¹: el número principal |
| fC(0) ⟨x⟩ | la misma magnitud, extrapolada frente a la profundidad de generación ⟨x⟩ |
| stat | el error de regresión de la extrapolación frente a α⁻¹ |
| syst α⁻¹, syst ⟨x⟩ | la dispersión de fC(0) sobre todas las ventanas estadísticamente indistinguibles, para cada una de las dos |
| fC'(0) α⁻¹, fC'(0) ⟨x⟩ | con qué rapidez cae la colección con la profundidad, según cada una de las dos |
| EU (meV) | energía de Urbach de la cola sub-gap |

Las demás columnas son diagnósticos de los ajustes; el manual explica cada una.
Las líneas sobre la tabla dicen cuántos puntos tuvo la ventana más corta y cómo
se eligieron las ventanas.

**Lea `syst` antes que `stat`.** Suele ser el mayor de los dos, y es la parte
que no se arregla midiendo mejor.

Los paneles muestran los ajustes. Cada uno sombrea la ventana que usó en el color
del dispositivo y dibuja ese tramo de la recta continuo, así que se ve qué puntos
produjeron el número. Desmarque **Rangos automáticos** para fijar una ventana a
mano, en la unidad en que se dibuja cada panel.

---

## 5. Compruébelo antes de creérselo

**Consistencia → Ejecutar todas las comprobaciones.** Todas las pruebas en una tabla,
primero los fallos.

La que más importa es **EQE ≤ la absortancia modelada del absorbedor**. Un
dispositivo no puede colectar más electrones que fotones absorbió el absorbedor,
así que si eso falla, el modelo óptico está mal y todo lo que viene después lo
hereda. Corrija el apilamiento antes de citar nada.

Cada fila declara el umbral contra el que se la calificó y qué cambiar.

---

## 6. Cuando una comprobación falla

La causa habitual es una capa cuyas n y k tabuladas no describen la película que
tiene delante. **Obtención de n,k → A partir de R y T medidas**, un menú de la
barra de herramientas, ajusta
las dos constantes a una medición de esa película desnuda sobre su sustrato, con
un modelo de osciladores consistente con Kramers-Kronig, y **Añadir a los
materiales del apilamiento** devuelve el resultado al apilamiento.

---

## 7. Conserve el resultado

- **Guardar sesión** escribe el apilamiento, cada material creado en tiempo de
  ejecución con sus n y k, y los ajustes de las dos pestañas de análisis en un
  único archivo `.oqe`.
- Cada botón de exportación (**Exportar espectros...** y los demás) escribe una cabecera que nombra el apilamiento, el
  absorbedor, el espectro, el libro de materiales y la compilación que lo
  produjo. Guárdela con los números.
- **Ayuda → Acerca de → Copiar este informe** le da las versiones de todo, que es
  lo que hace reproducible un resultado un año después.

---

## Dónde leer más

La pestaña **Documentación** es el manual completo: las ecuaciones, qué supone
cada ajuste, dónde se rompe, y qué significa cada advertencia. La sección 6,
Consistencia, es la primera que hay que leer si solo va a leer una.
