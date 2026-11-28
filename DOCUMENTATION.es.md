# OptiQE

*Análisis óptico y de colección de carga en celdas solares de película delgada.*

Seis pestañas y una barra de herramientas, documentadas más abajo con lo que
calcula cada una, las ecuaciones que hay detrás y dónde se rompen las suposiciones.

| Pestaña | Contiene |
|---|---|
| Apilamiento óptico | Definición del apilamiento óptico y respuesta óptica, implicaciones para la fotocorriente, barridos de fotocorriente frente a espesor |
| Funcionamiento solar | La fotocorriente bajo la luz elegida: J_SC,max por capa y Jsc,EQE, el balance de pérdidas ópticas y el impacto de la elección del conjunto de datos |
| Análisis de IQE | De EQE de varias celdas a IQE, y luego fC(0), fC'(0), banda prohibida a partir de EQE frente a Tauc, y cola de Urbach |
| Modelo de colección fC(x) | Ajustes de IQE con modelos analíticos de portadores minoritarios y ambipolar |
| Consistencia | Autocomprobaciones de consistencia, informa primero de los fallos |
| Ayuda | Documentación, Registro de cambios, Acerca de |

Las acciones que afectan a toda la sesión están en la barra de herramientas: empezar una sesión nueva, abrir
y guardar una sesión, deshacer y rehacer cambios en un campo, escribir un informe para publicación, cambiar el libro de
constantes ópticas, obtener n y k a partir de una medición (el menú **Obtención de
n,k**, sección 5), y fijar el tema y el idioma de la interfaz.

Si solo lee una sección, lea **6. Consistencia**. Ejecuta de una vez todas las
autocomprobaciones de la herramienta y dice, por orden de gravedad, si algo del
análisis actual es inconsistente. La mayoría de los números equivocados que esta
herramienta puede producir vienen de entradas equivocadas y no de ajustes
equivocados, y una entrada equivocada no hace que un ajuste falle: hace que tenga
éxito y devuelva algo plausible.

Convenios usados en todo el texto:

- **Notación.** Los superíndices se escriben como superíndices (mA/cm², cm⁻¹, R²),
  las letras griegas como letras griegas (α, σ, λ), y los subíndices como
  subíndices: E_g, T_f, f_C, J_SC,max. Eso vale en etiquetas, notas, descripciones
  emergentes, títulos de pestaña, botones, tablas de resultados y todas las
  figuras.

  **Las entradas de las listas desplegables y los títulos de los grupos son la
  excepción** y se leen en plano, como `fC`, `Tf` y `Eg`. La magnitud es la misma.

  `src/gui/notation.py` es la fuente única de todo esto, incluido el escapado que
  permite que un nombre de material que contenga `<` pase sin problemas a una
  etiqueta de texto enriquecido.
- Longitudes de onda en nm en la interfaz. Los modelos de colección trabajan
  internamente en CGS (cm, cm²/s, cm/s) y convierten en la frontera.
- La capa 0 es la frontal (la iluminada), la última capa es el medio de salida.
- Dentro del absorbedor, x = 0 es la cara iluminada.
- α = 4πk/λ, en cm⁻¹, con λ en cm.
- E = hc/λ con hc = 1239.84 eV·nm.

### Modos Básico y Avanzado

El selector a la derecha de la barra de herramientas elige entre dos vistas del
mismo programa. **Avanzado** muestra todas las pestañas y controles de este
manual. **Básico** conserva el camino que sigue un primer análisis, de un
apilamiento a su fotocorriente y de una EQE medida a fC(0), y oculta lo que
diagnostica, refina o amplía ese camino:

| Oculto en Básico | Dónde |
|---|---|
| Modelo de colección fC(x), Consistencia, Ajuste R / T, Registro de cambios | pestañas |
| Publicación, Materiales (otro libro), Obtención de n,k | barra de herramientas |
| Incoh. (capas intermedias), Rugosa por debajo, Dispersión, Analizar sección SEM, Invertir el orden | tabla del apilamiento |
| Ajuste R / T, Impacto de la elección de datos, la columna Jsc,EQE | Pila óptica y Operación solar |
| Errores de medida, geometría de R y T, método de IQE, Ajustar a, columna de reflectancia, Probar otros materiales, rugosidad, Ventanas de ajuste, el límite de sombreado A_par/A_act, Incertidumbre de las constantes ópticas, las columnas de resultados menos leídas | Análisis de IQE |

Ocultar un control no cambia ningún valor, así que un resultado en Básico es el
número que da Avanzado con los valores por defecto. Un ajuste oculto que no está
en su valor por defecto seguiría cambiando un resultado sin que se vea. Por eso,
pasar a Básico con uno de ellos activo pregunta si restablecerlo, conservarlo o
seguir en Avanzado, y abrir una sesión o el ejemplo que use uno pasa la ventana a
Avanzado y enumera lo que encontró. El modo se recuerda. Un primer arranque abre
en Básico; una instalación ya usada conserva Avanzado.

**Cómo leer este manual.** La pestaña de Ayuda muestra una sección cada vez. La
lista de contenido de la izquierda contiene las secciones y sus subsecciones; un
clic en cualquiera la abre, y Sección anterior y Sección siguiente avanzan en
orden. El cuadro de búsqueda recorre todo el manual y pasa a la siguiente sección
que contiene el término.

---

## 1. Apilamiento individual

Calcula la reflectancia, la transmitancia, la absortancia capa por capa, el campo
interno y el perfil de generación, y el balance de fotocorriente de un
apilamiento de capas.

### El método de la matriz de transferencia

Cada interfaz entre medios con índices complejos ñ₁ y ñ₂ aporta una matriz
característica construida con los coeficientes de Fresnel a incidencia normal,

```fixed
r = (ñ₁ − ñ₂)/(ñ₁ + ñ₂)        t = 2ñ₁/(ñ₁ + ñ₂)

I₁₂ = (1/t) · [ 1  r ]
                [ r  1 ]
```

y la propagación a través de una capa de espesor d aporta

```fixed
L = [ exp(−iξd)      0      ]        ξ = 2πñ/λ
    [    0       exp(+iξd)  ]
```

La matriz del sistema es el producto ordenado

```
S = I₀₁ · L₁ · I₁₂ · L₂ · … · I_{L−2,L−1}
```

del que se obtiene

```
R     = |S₁₀/S₀₀|²
t_amp = 1/S₀₀
T     = |t_amp|² · Re(ñ_exit)/Re(ñ_entry)        de razón de amplitudes a razón de potencias
```

El factor Re(ñ_exit)/Re(ñ_entry) convierte una razón de amplitudes en una razón de
potencias entre medios de índice distinto. Implementación: `src/tmm/physics.py`.

### Lámina posterior incoherente

Una lámina gruesa del lado de salida (un sustrato de vidrio en una celda n-i-p, o
cualquier apilamiento después de "Invertir el orden del apilamiento") se trata de
forma incoherente, exactamente igual que el superestrato frontal. Se detecta por
el nombre del material de la última capa, con la misma prueba de lámina que
se usa al frente, y su espesor se fija en su propia fila, en milímetros.
Invertir el apilamiento convierte por tanto una lámina frontal en una
posterior de manera automática, e intercambia con ella los dos campos de espesor.

La contabilidad es una serie geométrica sobre los viajes de ida y vuelta entre la
película y la cara externa de la lámina:

```
x           = R_b · R_ga · τ²                  un viaje de ida y vuelta
F           = T_f / (1 − x)                    flujo total que entra en la lámina
T_out       = F · τ · (1 − R_ga)               sale por detrás
A_slab      = F · (1 − τ) · (1 + R_ga · τ)     ambos pasos
B           = F · τ² · R_ga                    devuelto a la película
R_total     = R_f + T_b · B
A_film_2nd  = (1 − R_b − T_b) · B              segundo paso por la película
```

τ es la transmitancia de intensidad de un solo paso por la lámina y R_ga la
reflectancia de su cara externa. R_b y T_b, la respuesta de la película vista
desde el lado de la lámina, salen de un segundo cálculo coherente con los
vectores de índice y espesor invertidos: la reflectancia depende de la dirección,
así que los atajos por reciprocidad no valen.

El haz que regresa se absorbe en la película además de reflejarse, y A_film_2nd se
reparte entre las capas usando el perfil de campo con iluminación posterior.
Omitirlo rompería la conservación de la energía y subestimaría el absorbedor.

Verificado en `tests/validate_back_slab.py`: la energía se conserva con el mismo
1e-4 que el apilamiento liso (la lámina no añade ningún error), una lámina
transparente con índice adaptado reproduce exactamente el cálculo coherente, T y
A_slab varían de forma monótona con el espesor, y una lámina de 20 µm muestra una
curvatura de franjas 1465 veces menor que el cálculo coherente del mismo
apilamiento, coincidiendo con él en el nivel medio dentro de 0.002.

### Capas semiinfinitas

La primera y la última capa son semiinfinitas: su espesor nunca entra en un
factor de fase. Por eso el editor del apilamiento deshabilita esas dos celdas de
espesor.

El medio de salida tiene una sutileza más. Si el espesor de la última capa se
escribe como 0, se trata como un sustrato semiinfinito real y T se normaliza
frente a su índice. En caso contrario la salida se toma como aire. Esto reproduce
el convenio del cuaderno original de Mathematica.

### Capas coherentes e incoherentes, y por qué un apilamiento necesita ambas

Cada capa del apilamiento se trata de una de dos maneras, y la diferencia no es
una comodidad numérica. Es una afirmación sobre si la luz en esa capa todavía
recuerda su fase.

**Coherente.** Se suman amplitudes, complejas, con la fase seguida a través de la
capa:

```fixed
L = [ exp(−iξd)  0        ]        ξ = 2πñ/λ
    [ 0          exp(+iξd) ]
```

Las ondas hacia adelante y hacia atrás interfieren. La reflectancia oscila con el
espesor y con la longitud de onda, y el campo dentro de la capa tiene una
estructura de onda estacionaria que fija dónde se generan los portadores. Este es
el tratamiento correcto para una película delgada, y la interferencia es real y
medible.

**Incoherente.** Se suman intensidades, se descartan las fases, y las reflexiones
múltiples se suman como una serie geométrica sobre los viajes de ida y vuelta:

```
R = R₁ + T₁² R₂ τ² / (1 − R₁ R₂ τ²)          τ = transmitancia de intensidad de un paso
```

No aparecen franjas, porque no queda fase con la que interferir.

#### Qué tratamiento recibe una capa, y por qué

La magnitud que decide es la **longitud de coherencia** de la iluminación
comparada con el camino óptico a través de la capa. Un monocromador de ancho de
banda finito Δλ produce luz cuya longitud de coherencia es aproximadamente

```
L_c ≈ λ² / Δλ
```

Para λ = 600 nm y un Δλ típico de 5 nm, L_c vale unos 70 µm. Una película de
300 nm es mucho más corta que eso, así que las ondas que avanzan y las que
regresan siguen correlacionadas e interfieren: coherente. Un sustrato de vidrio
de 1.1 mm es unas quince veces más largo, así que para cuando la luz vuelve ha
perdido cualquier relación de fase fija con la onda que entró: incoherente.

Hay una segunda razón, independiente, y se aplica incluso con una fuente
perfectamente coherente. Una lámina de vidrio de 1 mm tiene unas 10⁴ longitudes
de onda de espesor, así que sus franjas están separadas por aproximadamente
Δλ = λ²/2nd ≈ 0.1 nm. Ningún instrumento de este flujo de trabajo resuelve eso, y
además la lámina no es plana ni uniforme hasta una fracción de longitud de onda a
lo ancho del haz. Tanto la medición como la muestra promedian y borran las
franjas. Calcularlas de forma coherente produciría en el modelo una estructura que
no puede existir en los datos, y un ajuste de espesor se pondría a perseguirla.

#### Cómo se toma aquí la decisión

De forma automática, a partir del nombre del material: una capa frontal o de
salida cuyo material sea vidrio, soda-lime, sílice fundida, cuarzo, N-BK7 o SiO2
se trata de forma incoherente, y su espesor viene del campo aparte de la lámina,
en milímetros, y no de su fila en la tabla.

La prueba mira el material en sí, no el nombre entero. Un nombre lleva su fuente
entre paréntesis y a menudo un calificador entre corchetes, y ambos se quitan
antes de comparar, y la comparación se ancla al principio: "Glass [soda-lime,
clear] (Rubin 1985)" es una lámina de vidrio y se trata como tal, mientras que
"FAPbI3 on glass [1.43] (Khan 2024)" es una película de perovskita medida sobre
una y no lo es. Todo lo demás es coherente. Renombrar un material cambia por tanto su
tratamiento, lo cual es deliberado y es la razón por la que nombrar los materiales
es funcional y no cosmético.

La regla práctica: **películas delgadas coherentes, sustratos y superestratos
incoherentes.** Si una capa es más gruesa que unos pocos micrómetros, lo casi
seguro es incoherente. Si es más delgada que un micrómetro, coherente.

#### Qué cuesta

Los dos tratamientos se encuentran en una interfaz, y esa unión es donde el modelo
es más débil. La lámina frontal incoherente contabiliza por ahora su propia
absorción en un único paso hacia adelante, mientras que la luz reflejada por la
película la atraviesa otra vez, y esa asimetría deja escapar alrededor del 1% de
la energía a longitudes de onda cortas. El mismo apilamiento sin el vidrio
conserva la energía dentro de 7×10⁻⁵. La curva de comprobación de energía de la
pestaña Apilamiento individual lo muestra directamente, y la pestaña Consistencia
lo informa. La lámina posterior sí contabiliza los dos pasos, así
que las dos todavía no son simétricas.

### Capa frontal incoherente (vidrio)

Un superestrato de vidrio de 1 mm tiene unas 10⁴ longitudes de onda de espesor.
Sus franjas de interferencia están separadas muy por debajo de cualquier
resolución de medida realista, y tratarlo de forma coherente produce franjas que
son un artefacto. Por eso se trata de forma incoherente: las intensidades se
suman, las fases no.

La lámina frontal aporta

```
R_glass = |(n₀ − ñ_f)/(n₀ + ñ_f)|²
t_glass = exp(−2π·Im(ñ_f)·d_f/λ)              atenuación de amplitud en un paso
T_glass = |2n₀/(n₀ + ñ_f)|² · Re(ñ_f)/Re(n₀) · t_glass²
```

y el apilamiento coherente que está detrás se acopla mediante una suma
incoherente de reflexiones múltiples entre la cara posterior del vidrio y el
apilamiento de películas:

```
Transmission = T_glass · T_stack
Reflection   = R_glass + T_glass² · R_stack /(1 − R_glass·R_stack)
T_inc_amp    = t_glass · t_interface / sqrt(1 − R_glass·R_stack)
```

El 1/(1 − R_glass·R_stack) es la serie geométrica de la luz que rebota entre el
vidrio y el apilamiento.

La rama incoherente se selecciona automáticamente cuando el material de la capa
frontal es uno de los materiales de ventana citados arriba, comparado al
principio del nombre y con la fuente y el calificador entre corchetes quitados.
Una capa frontal con otro nombre se trata como una interfaz coherente normal. Renombre el material
para controlarlo.


#### Qué capas son gruesas, y dónde se fija su espesor

Lo decide el estante. Todo material en **Ambiente, vidrio y sustratos** es una
ventana, un sustrato o un encapsulante, y uno de ellos en cualquiera de los dos
extremos del apilamiento se resuelve como una lámina incoherente. El aire es la
excepción: es aquello en lo que está el apilamiento y no algo sobre lo que el
apilamiento se construye, y el ambiente no tiene otro lado.

Eso reemplaza una prueba sobre la forma de escribir el nombre. Leer el estante
es más fiable por la misma razón por la que existe toda la capa de procedencia,
porque alguien ya miró cada material y anotó qué clase de cosa es, y además
recoge miembros que una prueba por nombre no ve, entre ellos el encapsulante de
silicona.

**El espesor se fija en la fila de la propia capa, en milímetros.** El
encabezado conserva la unidad del caso ordinario y la excepción se marca sola:
una película dice `130` bajo un encabezado que dice nm, y una ventana dice
`1.1 mm`. Un milímetro escrito en una casilla de nanómetros es
1100000, seis ceros que equivocar.

**Un espesor en nanómetros es un número entero**, igual que una rugosidad y su
longitud de correlación. Dos decimales en el espesor de una capa gastaban el
ancho de la columna en dígitos que nadie puede medir, y aquí lo guardado sigue a
lo mostrado igual que con los milímetros: un cuadro que dice 486 sobre un modelo
que calcula con 486.4 es peor que cualquiera de las dos cifras, así que la celda
redondea y al solucionador se le da lo que la celda muestra. Un ajuste que llega
a 486.4 nm aplica 486, y lo dice.

Medio nanómetro, que es lo peor que puede estar una celda redondeada, vale como
mucho 4.5 µA/cm² en el dispositivo de ejemplo incluido, el 0.02% de su
fotocorriente. Todas las capas redondeadas del mismo modo a la vez, que es una
cota y no un caso, son 20 µA/cm², el 0.09%.

La rugosidad es menos inerte que el espesor y conviene saberlo: pasar σ de 12.5 a
13 nm en ese dispositivo mueve la reflectancia modelada 1.0 punto porcentual a
800 nm y 0.44 pp en todo el espectro, frente a los 2 pp que provocan un aviso de
la comprobación de consistencia. Un proyecto escrito por una versión anterior
conserva su σ fraccionaria en el archivo y se redondea al cargarlo.

La dispersión de espesor es la excepción, con un decimal. Está limitada a una
décima parte de su propia capa, así que los números enteros redondearían a cero
el límite de cualquier capa de menos de cinco nanómetros y quitarían la función
a las capas delgadas por completo.

Es un valor por defecto y no un veredicto, porque algunos materiales de ese
estante son delgados en algunos dispositivos: el fluoruro de magnesio es cien
nanómetros de capa antirreflejo tan a menudo como es una ventana. Desmarque la
casilla **Incoh.** de la capa y su fila vuelve a nanómetros y se resuelve como
una película coherente más.

#### Capas incoherentes dentro del apilamiento

Cualquier capa puede ser incoherente, no solo los dos extremos. La
columna **Incoh.**, justo antes de **Activa**, indica cuáles. En la primera y la
última fila la marca es la elección de lámina descrita arriba. En cualquier otra
posición hace incoherente a esa capa donde está: un laminado vidrio/vidrio, un
encapsulante entre dos celdas, un sustrato grueso entre un recubrimiento frontal
y el dispositivo. Los vidrios, láminas y encapsulantes empiezan marcados al
añadirlos. El fluoruro de magnesio y la sílice no, por la razón de arriba. El
absorbedor no se puede marcar, porque su perfil de generación es su campo
coherente. Una capa interior conserva su espesor en nanómetros, así que un
milímetro de vidrio se escribe 1000000.

El solucionador corta el apilamiento en bloques coherentes en cada capa
incoherente, resuelve cada bloque desde ambos lados y encadena bloques y láminas
como bipuertos de intensidad. Es el método del cuaderno de Kurt Taretto, que se
conserva como `tests/reference/tmm_core.py`. La absorción de cada bloque
coherente se reparte entre la luz que entra por delante y por detrás. Una capa
incoherente absorbe (f + b)(1 − e<sup>−αd</sup>) de los dos flujos f y b que le
llegan, y su perfil de generación son los dos decaimientos de Beer–Lambert. Sin
ninguna marca interior, el cálculo es el que solo tiene incoherentes las capas de los extremos, bit a bit.

`tests/validate_incoherent_layers.py` lo comprueba de tres maneras. Frente al
código de Kurt, R y T coinciden a 7×10⁻¹⁶. Frente al cálculo coherente promediado
sobre la fase de la capa, coinciden a 2×10⁻¹⁶ con un frente de índice adaptado. La
energía se conserva con el mismo error de integración que el cálculo coherente.
El ajuste, el barrido, el análisis de colección y el modelo de colección usan las
mismas marcas.


**Un apilamiento puede nombrar su propio ambiente.** Escribir un dispositivo como
Aire / Vidrio / ... / Aire es corriente, y el aire de delante no es una capa: es
el medio en el que todo el cálculo ya está. Por eso el cálculo empieza en el
vidrio, que conserva sus milímetros y su tratamiento incoherente, y las filas que
nombran el ambiente se saltan. Una línea bajo la tabla de capas dice cuáles son,
sus celdas de espesor se vacían y se deshabilitan, y un botón las quita si
prefiere ordenar la tabla.

Saltarlas es exacto y no una comodidad. Una capa de ambiente lleva el mismo
índice que el ambiente, así que la interfaz entre ambos no refleja nada y la capa
no absorbe nada con ningún espesor. En un apilamiento vidrio / ITO /
MeO-2PACz / MAPbI₃ entre 330 y 850 nm las dos escrituras coinciden en todos los
dígitos que el programa imprime, 20.5567 mA/cm² de fotocorriente del absorbedor
en ambos casos, con una diferencia exactamente nula. Todo lo
que apunta a la lista de capas se renumera con ella, así que la capa activa, la
interfaz rugosa y la dispersión de espesor siguen en las capas que eligió.

Solo se hace cuando detrás del ambiente hay una lámina, y esa condición no es
cosmética. Una capa al frente del apilamiento es el medio de entrada semiinfinito
y su espesor tabulado nunca se lee, así que ascender una película corriente a esa
posición tiraría su espesor sin decirlo. Una lámina no tiene ese problema, porque
su espesor viaja aparte, en milímetros.

### Campo y perfil de generación

Dentro de la capa coherente j el campo se reconstruye a partir de las matrices
parciales del sistema S′ (todo lo que está delante de la capa) y S″ (todo lo que
está detrás):

```fixed
E(x) = T_inc_amp · [ S″₀₀ exp(−iξ(d−x)) + S″₁₀ exp(+iξ(d−x)) ]
       ------------------------------------------------------------
       S′₀₀ S″₀₀ exp(−iξd) + S′₀₁ S″₁₀ exp(+iξd)
```

La tasa local de absorción, es decir el perfil de generación salvo una constante,
es

```
G(x, λ) = Re(ñ) · α · |E(x)|²
```

y la absortancia de la capa es su integral sobre la capa. Este G es el que usan
las pestañas de IQE y del modelo de colección, y es la razón por la que esas
pestañas no necesitan una aproximación de Beer-Lambert.

### Comprobación de energía

`R + T + ΣA` se calcula en cada longitud de onda y se informa como error
porcentual.

Se informa en la línea de estado bajo el apilamiento, como media y como máximo, y
otra vez en la pestaña Consistencia. No tiene figura propia:
en un apilamiento convergido el error se queda en una centésima de por ciento y
no se mueve. El
espacio lleva ahora el balance de pérdidas por capa que se describe más abajo.

La integral de absortancia por capa muestrea cada celda en su **punto medio**.
Antes muestreaba el borde izquierdo, lo que hacía de la integral de la capa una
suma de Riemann por la izquierda de primer orden: el error de energía caía
entonces solo linealmente con el paso de integración en vez de converger, y
marcaba del 0.5 al 2% en un apilamiento normal. El muestreo en el punto medio es
de segundo orden con el mismo número de muestras, y el error cae ahora 4 veces por
cada refinamiento de 2, llegando a alrededor de 1e-4 con un paso de 2 nm.
Versiones anteriores de este documento culpaban de esos residuos del orden del por
ciento a datos n,k inconsistentes; eso era falso, eran el integrador.

**La fuga en el vidrio frontal incoherente está corregida.** Era tal como
describía antes esta sección: a la absortancia de la lámina frontal se le cobraba
un solo paso hacia adelante, así que la luz reflejada por la película volvía a
cruzar el vidrio sin ser absorbida. La serie de reflexiones múltiples también
omitía los dos pasos por el volumen, usando una razón `R_glass·R` donde debía ser
`R_glass·R·τ²` con τ la transmisión de volumen en un paso.

Ambos se suman ahora correctamente. La comprobación de energía cierra por tanto
con un vidrio frontal presente, y A_par incluye la luz que el propio vidrio
absorbe en los dos pasos.

fC(0) no se ve afectado por esto. Se lee del perfil de generación coherente, y su
ventana de ajuste está en el visible, donde el vidrio apenas absorbe.

### El panel de balance de pérdidas por capa

La segunda figura de la columna de gráficas dibuja la absortancia de cada capa
frente a la longitud de onda, cada curva con el nombre de su material y precedida
por su índice de capa, más el total parásito como línea de trazos. El absorbedor
se dibuja con trazo grueso.

Responde a la pregunta que sigue a R y T. Una celda que refleja el 12% y transmite
el 8% tiene el 80% restante, y lo único que merece saberse a continuación es cómo
se reparte ese 80% entre el absorbedor y todo lo demás. Una curva con máximo en el
azul es una capa ventana que hay que adelgazar; una plana por debajo de todo es un
electrodo que hay que cambiar. El índice de capa está en cada entrada de la leyenda
porque una celda semitransparente tiene dos electrodos de ITO y dos entradas que
dijeran `ITO (Minenkov 2024)` serían indistinguibles justo en el caso para el que
existe el panel.

Las capas cuya absortancia máxima está por debajo del 0.05% se dibujan pero se
dejan fuera de la leyenda, para que un medio de salida de aire no ocupe una
entrada con una línea en cero. El panel tiene su propia tira de visibilidad: con
ocho capas, la comparación interesante suele ser dos de ellas frente al
absorbedor.

La leyenda va dentro de los ejes y no en el margen, y ninguna gráfica de esta
columna declara una altura mínima. Las dos cosas son la misma lección. Una leyenda
fuera de los ejes se coloca quitándoles ancho, y ocho nombres de material dejaban
en nada un panel bajo; una altura mínima en un panel de una disposición elástica
no es un suelo bajo ese panel sino una porción fija que se quita a sus vecinos, que
es como los 160 px de la comprobación de energía dejaron la figura de R/T/A en
71 px de alto en una pantalla de 1366 por 768.

Los mismos números, integrados contra el espectro, son los que el diálogo de
Balance de pérdidas ópticas informa como corrientes.

### Evidencia de que la óptica es correcta

El solucionador se comprueba contra tres referencias que no dependen de él, en
`tests/validate_reference.py`:

* **Forma cerrada**, donde existe: interfaces de Fresnel desnudas, una película de
  media onda ópticamente ausente, la fórmula de cuarto de onda, la atenuación de
  Beer-Lambert.
* **El `tmm` de Steven Byrnes**, un paquete escrito de forma independiente. Sobre
  un apilamiento de dispositivo real entre 400 y 800 nm la reflectancia coincide
  dentro de 4e-16, la transmitancia dentro de 3e-19 y la absortancia por capa
  dentro de 3e-06. El camino del vidrio incoherente se comprueba igual contra
  `inc_tmm`. Es una dependencia solo de las pruebas, ausente del ejecutable; su
  nombre choca con el de este paquete, así que la prueba lo carga primero y lo
  guarda con otro nombre.
* **Conservación**, afirmada y no impresa, en tres apilamientos.

Más un viaje de ida y vuelta: se construye una EQE a partir de una función de
colección conocida exactamente, se la hace pasar por toda la cadena, y fC(0)
vuelve con una exactitud mejor que 0.015.

Esto importa por lo que descarta. La herramienta discrepa de la medición en el
ultravioleta cercano, y la comprobación cruzada establece que la discrepancia no
está en el solucionador: con entradas idénticas reproduce una implementación
independiente hasta trece decimales. Vea la nota sobre la reflectancia en el UV
cercano más abajo.

### La discrepancia en el UV cercano

Una EQE medida que supera la absortancia modelada del absorbedor dice que se
colectaron más electrones que fotones se absorbieron, lo cual no puede ocurrir.
Donde esto ocurra vale la pena comprobar si las violaciones caen en una sola banda
en vez de estar repartidas por el espectro, porque una banda señala a las
constantes ópticas de una capa. En celdas de perovskita sobre un óxido conductor
transparente la banda que hay que mirar es el UV cercano, aproximadamente
**330 a 400 nm**.

La causa es la reflectancia modelada, que es **de 12 a 16 puntos porcentuales
demasiado alta** entre 330 y 370 nm, mientras que coincide dentro de 2 o 3 puntos
a 500 nm. El modelo tira por tanto en la superficie frontal alrededor del 15% del
UV cercano incidente que los dispositivos sí admiten. Reescalar la absortancia
modelada con la luz que realmente entró, `(1−R_meas)/(1−R_model)`, baja la peor
razón de 1.15–1.26 a 0.999–1.044, lo que da cuenta prácticamente de todo.

Como el solucionador está verificado, esto es un problema de entrada: las
constantes ópticas en el UV cercano del apilamiento frontal, lo más probable el
ITO, cuya absortancia modelada sube de 0.029 a 450 nm a 0.162 a 330 nm. Nótese que
la tabla n,k empieza en 325 nm y el fallo empieza en 330: los datos no son fiables
en el borde de su propio rango, que es un problema distinto de ser extrapolados
más allá de él.

**A qué afecta esto.** La ventana de ajuste de absorción fuerte queda por debajo
de 0.5d en α⁻¹, 318 nm para un absorbedor de 636 nm, sobre puntos con A_par/A_act
por debajo del 10%, lo que la sitúa en longitudes de onda alejadas de la banda
dañada. Las ventanas de Urbach y de
absorción débil también están lejos de ella. Así que fC(0), fC'(0) y E_U no se
apoyan en ella. El balance de pérdidas ópticas, la fotocorriente y cualquier
afirmación sobre A_par sí.

### Dispersión de espesor

Una película no tiene un solo espesor en todo el punto iluminado. Donde varía, las
franjas que predice un cálculo de espesor único quedan borradas, y ningún espesor
único reproduce una reflectancia que la variación ya ha suavizado. Marque
**Dispersión de espesor** en la pestaña Apilamiento individual, elija una capa y
dele una desviación estándar en nm.

No es la corrección de interfaz rugosa de más abajo, y las dos pueden estar
activas a la vez. La rugosidad saca luz de la dirección especular en una frontera;
una dispersión mantiene todos los rayos especulares y varía el camino óptico. Una
película puede tener las dos cosas.

El cálculo se repite en cada espesor muestreado y se promedian las
**intensidades**: R, T, la absortancia de cada capa y el perfil de generación. Las
amplitudes y las matrices características no se promedian nunca, porque eso es un
promedio coherente y conserva las franjas que el ejercicio existe para eliminar.

Cuando la capa que varía es el absorbedor, su perfil necesita cuidado, ya que el
perfil de cada muestra vive en su propio intervalo y no se pueden sumar punto a
punto en profundidad absoluta. El promedio se hace sobre ξ = x/d y se informa en
x = ξ·d̄, y lo que allí se promedia es g = G·d en vez de G. Ese factor hace que la
integral de cada muestra sobre ξ sea igual a su propia absortancia, así que la
media integra exactamente a la absortancia media; sin él el resultado es d̄·⟨A/d⟩,
bajo en alrededor del 1% de la absortancia con una dispersión del 10%.

La distribución es gaussiana cortada en tres desviaciones estándar y muestreada en
los nodos de Gauss-Legendre de ese intervalo, pesados por la gaussiana. Quince
reproducen su media y su varianza mejor que una parte en un millón. La regla
natural para una gaussiana sobre toda la recta sería Gauss-Hermite, pero con
quince puntos sus nodos llegan a seis desviaciones estándar y muestrean espesores
que la película no puede tener; truncar una regla de Gauss invalida sus pesos, y
por eso esta es de Legendre.

N muestras cuestan N cálculos, 0.58 s con N = 15 y el perfil activado. La
optimización que lo dejaría en 1.2 veces en vez de quince, reutilizando los
productos parciales de matrices por encima y por debajo de la capa que varía, está
descrita en `paper/thickness_averaging_design.md` y no está implementada, porque
detrás de un botón Calcular la fuerza bruta es suficientemente rápida.

**Se aplica solo al cálculo del Apilamiento individual.** El ajuste de espesor, la
pestaña de IQE, el barrido de espesor y los paisajes de coste corren a un solo
espesor.

### Rugosidad

**Qué es la interfaz rugosa y cuánto puede valer σ.** Una sola interfaz es
rugosa. Las demás son planas y cada capa conserva el espesor escrito, de modo que
la rugosidad no se traslada a las capas de arriba. El modelo describe entonces una
capa que nivela la superficie rugosa que tiene debajo, y solo puede hacerlo si es
más gruesa que la rugosidad: σ queda limitada al espesor de la más delgada de las
dos capas de la interfaz. Marque **Conformal layer at the rough interface** (aparece
bajo la tabla cuando hay una interfaz rugosa) cuando la capa delgada es un
recubrimiento que sigue la superficie, como una monocapa autoensamblada sobre ITO
rugoso. Su espesor deja de limitar σ; la rugosidad llega a su otra cara y el límite
pasa a ser el menor entre la capa recubierta y la capa siguiente al recubrimiento.
Para ITO (115 nm) / HTL (10 nm) / perovskita (40 nm) el límite en la interfaz
ITO-HTL es 10 nm sin marcar y 40 nm marcada. La casilla cambia el límite, no el
cálculo de la dispersión. La misma casilla está en Fit R / T y en la pestaña IQE.

Se puede incluir una única interfaz rugosa. El modelo es una corrección escalar de
dispersión, no un tratamiento vectorial riguroso.

La reflectancia y la transmitancia especulares se atenúan con

```
f_R = exp(−4 n_i² · A)        f_T = exp(−(n_t − n_i)² · A)

A = (2πσ/λ)² / (1 + (2πL_c/λ)²)
```

con σ la rugosidad RMS y L_c la longitud de correlación lateral. La luz que se
saca de los haces especulares no se descarta: se redistribuye como flujo difuso,
se acopla hacia adelante con una eficiencia que interpola entre la transmitancia
de Fresnel especular y el valor difuso (45°), y luego se absorbe en las capas
detrás de la interfaz rugosa con un aumento de camino óptico 1/cos θ_t.

**Límites de validez.** Este es un tratamiento escalar (de Kirchhoff) y se degrada
a medida que σ crece:

| σ/λ | Estado |
|---|---|
| por debajo de ~0.02 (σ ≲ 10 nm en el visible) | fiable; la atenuación está cerca del resultado escalar exacto |
| 0.02 a ~0.1 (σ ≈ 10 a 50 nm) | usable como corrección, tome el σ extraído como efectivo |
| por encima de ~0.1 (σ ≳ 50 nm) | no confiable; dominan la dispersión múltiple y el sombreado |

Nótese además que σ debe quedar bastante por debajo de los espesores de las capas
a ambos lados, ya que una interfaz rugosa comparable a la capa es una capa
gradual, no una interfaz.

**La rugosidad es degenerada con el espesor de capa** frente a la reflectancia
especular sola, y con los errores en n,k. Deliberadamente no es un parámetro
ajustado. Use el barrido de sigma (pestaña de IQE) para ver el compromiso de forma
explícita.

**Cómo declararla.** La tabla del apilamiento lleva una casilla "Rugosa por debajo"
en cada capa, que significa la frontera entre esa capa y la siguiente hacia abajo.
Marcarla muestra a su lado los campos σ y Lc. Solo se admite una interfaz rugosa,
así que marcar una borra cualquier otra, y la última capa no puede llevar ninguna
porque no hay nada debajo de ella. El ajuste se guarda con el apilamiento, lo usan
el cálculo del Apilamiento individual y Tf, y se comparte en ambos sentidos con el
diálogo de ajuste de espesor: un ajuste iniciado desde aquí lo hereda, y un ajuste
que lo cambie publica el cambio de vuelta, de modo que las dos vistas no pueden
discrepar en silencio.

### Invertir el apilamiento

"Invertir el orden del apilamiento" da la vuelta a la lista de capas en el sitio,
que es la manera de modelar la iluminación desde el otro lado. La capa activa, la
interfaz rugosa y todos los espesores siguen a la inversión: una interfaz entre
las capas k y k+1 pasa a ser la interfaz entre n-2-k y n-1-k. Marcarla dos veces
restaura el original.

### Mover una capa

Arrastre una fila por su número, en la franja que baja por la izquierda de la
tabla. La capa se mueve a medida que el puntero cruza cada frontera, así que el
apilamiento bajo el cursor es siempre el que quedaría si se soltara el botón
ahora.

Todo lo que lleva la fila se mueve con ella: el material, el espesor, la marca
Activa, una interfaz rugosa, una dispersión de espesor y los dos parámetros de
rugosidad. El espesor sobrevive al paso por las posiciones frontal y de salida,
donde está deshabilitado y se informa como cero, así que arrastrar una capa más
allá del frente y de vuelta la deja como estaba en vez de vaciarla. Lo que no
sobrevive es lo que no puede aplicarse donde la capa aterrizó: la capa de salida
no tiene nada debajo, así que una interfaz rugosa soltada ahí se borra, y las
dos capas de los extremos son semiinfinitas, así que una dispersión de espesor
soltada en una de ellas también se borra.

La alternativa era quitar la capa e insertarla de nuevo, lo que pierde su
espesor y, si era el absorbedor o llevaba la interfaz rugosa, pierde eso
también.

### Rugosidad a partir de un corte transversal de SEM

**Definición del apilamiento → Analizar sección transversal SEM**, junto a
Cargar apilamiento, abre el análisis de cortes transversales de Kurt Taretto.
Abra la micrografía, indique la escala (escriba
la longitud de la barra de escala en nm y escriba su longitud en píxeles o haga
clic en sus dos extremos) y añada cada interfaz haciendo clic sobre ella
varias veces, de izquierda a derecha, donde se curve; termine con un clic
derecho o con Terminar. El rastreador busca en un corredor que sigue la línea
de sus clics, 20 filas por encima y por debajo al principio, ajustable por
interfaz en la tabla. Un corredor que sigue la interfaz puede ser lo bastante
estrecho para dejar fuera un borde vecino, algo que una banda de filas a todo
lo ancho no consigue cuando la superficie ondula. La polaridad del contraste
se sugiere a partir del corredor; compruébela.

Cada interfaz se rastrea columna a columna sobre el gradiente vertical de
intensidad, con precisión subpíxel. Tras quitar la tendencia lineal, la ventana
da su rugosidad rms σ, la longitud de correlación Lc (el punto 1/e de la
autocorrelación, con ajustes gaussiano, exponencial y autoafín), el error
estadístico que permite el campo de visión finito y si σ ha convergido en ese
campo. Para cada capa entre dos interfaces da el espesor medio y su rms. Con los
materiales de ambos lados elegidos de la biblioteca, estima además cuánta luz
saca cada interfaz del haz especular, sobre todos los pares de conjuntos de
datos de los dos materiales, y marca la peor interfaz.

**Usar su σ y Lc en el apilamiento** pone el par de una interfaz, en nanómetros
enteros, en la interfaz rugosa del apilamiento. Si todavía no hay ninguna
interfaz marcada como rugosa, pregunta a qué interfaz del apilamiento
corresponde el trazo. **Exportar resultados...** escribe los perfiles, el resumen, la
dispersión por par de datos y el informe, con una figura de conjunto.

Mire los trazos sobre la imagen antes de confiar en cualquier número. Donde un
trazo corre por el borde de su corredor, fue el corredor y no la imagen lo que
decidió dónde está la interfaz: esas columnas se marcan en rojo sobre la
imagen, y la ventana lo advierte y ofrece ensanchar el corredor y repetir. Una
interfaz con contraste inferior a 0,15 aproximadamente está poco restringida,
y el informe también lo indica.

### Ajustar espesores a R o T medidas

**Apilamiento óptico → Ajuste R / T** ajusta hasta tres espesores para
minimizar la suma de residuos al cuadrado frente a las R y/o T importadas, con
L-BFGS-B dentro de los límites mínimo/máximo de cada fila. Es una
subpestaña junto a Definición del apilamiento, y conserva los archivos
importados, los errores y los límites mientras se vuelve a cambiar el
apilamiento; al regresar se reconstruye con el apilamiento calculado por última
vez.

**Por qué tres.** No hay una razón numérica para un tope: la función objetivo
admite cualquier número de espesores libres. La razón es física, y es una
advertencia más que un muro. R y T son dos curvas suaves, y cada espesor adicional
compra otra manera de reproducirlas, así que pasados dos o tres la respuesta la
fija el punto de partida y no los datos. Tres es el tope porque un dispositivo con
una ventana, un absorbedor y un contacto posterior de espesor desconocido es un
caso real, y más allá de eso la respuesta deja de ser reproducible. Mire el paisaje
de coste antes de creerse un ajuste de tres capas. La lista de verificación
deshabilita las casillas restantes en cuanto hay tres marcadas, en vez de aceptar
una cuarta y negarse cuando se ejecuta el ajuste.

**Cómo se midió cada espectro forma parte del ajuste.** Tanto R como T llevan un
selector que dice hemisférica o especular. Con un apilamiento liso las dos son
idénticas y el ajuste no cambia nada. En cuanto una interfaz rugosa dispersa luz
difieren: el total del modelo incluye la parte difusa y un detector en el ángulo
especular no, así que ajustar una contra la otra sesga sigma y todos los espesores
que se compensan con ella. Se preguntan por separado porque una R de esfera
integradora junto a una T especular es una combinación corriente.

**Una sola interfaz rugosa, y llega al apilamiento solo junto con los espesores.**
La corrección de dispersión está deducida para una única frontera, así que el
modelo no tiene manera de representar dos, y la tabla del apilamiento impone el
mismo límite. Los campos de rugosidad de este diálogo parten de lo que declare la
pestaña Apilamiento individual y se escriben de vuelta en ella solo si también lo
hacen los espesores ajustados: con la aplicación automática desactivada, nada de
lo que se fije en el diálogo sale de él.

**Un ajuste convergido ejecutado con la aplicación automática desactivada ofrece
aplicarse.** La oferta llega después de dibujar la gráfica, nombra todos los
espesores que cambiaría, y su opción por defecto es No.

**Se dibuja todo el espectro medido; el ajuste usa una parte.** El apilamiento
se resuelve en el rango de longitudes de onda de la pestaña Stack definition,
reducido a los datos de cada capa que no se extiende más allá de ellos (metales y
conductores transparentes). Una R, T o absorbancia medida se dibuja con todo su
archivo; la parte fuera del rango resuelto aparece sombreada, y una línea sobre el
gráfico dice qué detiene el ajuste allí: ese rango, o la capa cuyo n,k termina. El
RMSE se calcula solo dentro del rango ajustado.

**Cada espesor ajustado aparece en su propia fila**, junto a los límites de la
capa, en la columna "Fit value", como en la pestaña IQE: con su error estadístico
para un archivo, como el intervalo entre archivos para varios, y en rojo cuando se
detuvo en un límite.

**El intervalo y el punto de partida son afirmaciones distintas.** El intervalo
dice dónde se le permite estar a la respuesta; el espesor actual de la capa dice
dónde empieza la búsqueda. Versiones anteriores partían del punto medio del
intervalo, lo que significaba que la respuesta dependía de lo ancho que se dibujara
el intervalo e ignoraba el único número que usted había elegido de verdad.

**Los intervalos son entradas y el ajuste nunca los reescribe.** Junto con lo
anterior, esto convierte "Aplicar automáticamente el espesor ajustado" en un punto
fijo: escribe el resultado en el apilamiento, el siguiente ajuste empieza allí, y
la respuesta no se mueve.

Antes no era así. La aplicación automática recentraba cada intervalo en el valor
ajustado, con el razonamiento de que un ajuste repetido debería empezar donde
aterrizó el anterior. Para una capa apoyada en un límite hacía lo contrario: abría
el intervalo más ancho justo por el lado hacia el que empujaba el optimizador, de
modo que cada ajuste repetido corría más lejos que el anterior mientras el coste
bajaba en cada paso y nada parecía ir mal. Una capa apoyada en un límite conserva
por tanto su intervalo.

Use **"Restablecer intervalos al espesor actual ±50%"** para recentrar de forma
deliberada.

**Un ajuste que se detiene en un límite se informa.** El valor vino del intervalo
y no de la reflectancia, y aparece en el panel de resultados, en la cabecera del
archivo exportado y como advertencia en la pestaña Consistencia. Suele significar
o que el intervalo es demasiado estrecho o que esa capa no está determinada en
absoluto por la reflectancia, lo que es corriente en capas transportadoras
delgadas. Nótese que Tf y A_par se calculan al espesor que devolvió el ajuste,
fijado o no.

Junto a R y T se puede importar una tercera medida, una absorbancia, con "contiene" indicando qué es el archivo: A = 1 - R - T (esfera integradora), OD = -log10 T u OD = -log10[T / (1 - R)]. El modelo se lleva a la misma forma antes de compararlo. Cada archivo se dibuja en cuanto se carga. Cada ajuste conserva su curva: el más reciente en trazo grueso y los tres anteriores más finos, cada uno en su color. **◀ Atrás** borra el ajuste más reciente, devuelve a la pila los espesores y la rugosidad que tenía antes de él (si se habían escrito en ella) y restaura la configuración con la que se hizo el ajuste anterior. Un material elegido en "Probar otros materiales" se dibuja aquí frente a la medida en cuanto entra en la pila.

"Probar otros materiales" clasifica los conjuntos de n,k también frente a una absorbancia, sola o con R y T; la tabla tiene una columna A RMSE (para una densidad óptica, en centésimas de unidad).

### Fotocorriente

```
Φ(λ)     = I(λ)/(hc/λ)                  flujo de fotones a partir de la irradiancia AM1.5G
J_SC,max = q ∫ A(λ) Φ(λ) dλ             por capa
```

Se informa por capa, así que "pérdidas parásitas" es la suma sobre todo lo que no
es la capa activa.

Se escribe J_SC,max, y no J_SC, en todo este manual y en toda la interfaz. Se
calcula a partir de una absortancia modelada que no contiene transporte, así que
es la corriente que la capa entregaría si se colectara cada fotón absorbido: un
techo, no una corriente de dispositivo.

### Balance de pérdidas ópticas

"Balance de pérdidas ópticas..." detalla adónde va la fotocorriente, como una
cascada y como una tabla. Cada fila es una corriente en mA/cm², así que los
términos reparten exactamente la corriente que el espectro incidente lleva en el
rango modelado:

```
J_incident
  − J_reflected            R
  − J_parasitic            cada capa que no es el absorbedor, detallada
  − J_transmitted          T
  = J_absorber             J_SC,max del absorbedor
```

Las capas que valen menos del 0.1% se agrupan en una sola fila de "otras capas"
para que el gráfico siga siendo legible. Las filas parásitas suman exactamente el
A_par por el que divide la pestaña de IQE, que es lo que mantiene consistentes las
dos vistas.

La última fila es el residuo no contabilizado. El balance es aritmética exacta
sobre la salida del TMM, así que lo que quede ahí es la propia fuga de energía del
modelo pesada por el flujo de fotones, y no un error de contabilidad. Espere unas
centésimas de por ciento de la corriente incidente, y bastante más con un vidrio
frontal presente.

La diferencia entre J_SC,max y una J_SC medida es aquello para lo que existen las
pestañas de colección.

**Impacto de la elección del conjunto de datos...**, junto al botón del balance de
pérdidas, responde a la pregunta que plantea la biblioteca: la mayoría de los
materiales comunes tienen varios conjuntos de datos publicados, y elegir uno ha
significado por lo general elegir una cita. Elija una capa y el diálogo recalcula
la fotocorriente del absorbedor con cada conjunto de datos de ese material por
turno, con todo lo demás tal como está, y lista cada uno frente al seleccionado,
junto a sus calificaciones de Kramers-Kronig y por debajo de la brecha. Lea las
calificaciones junto con los números: un conjunto de datos con un piso de
absorción recoge fotocorriente que la película real no recoge.

**Jsc,EQE**, la última columna de la tabla de fotocorriente, es la
corriente que predice el modelo de colección y no el techo óptico. La eficiencia
cuántica externa es el perfil de generación del absorbedor, normalizado al flujo
de fotones incidente, integrado contra f_C(x) a lo largo del absorbedor:

```
EQE(λ)  = ∫₀ᵈ G(x, λ) f_C(x) dx / Φ(λ)
J_SC,EQE = q ∫ EQE(λ) Φ(λ) dλ
```

Necesita una fC(x), así que muestra un guion hasta que se pulsa **Calculate fC(x)
and IQE** en la pestaña Modelo de colección; la fC(x) usada es la que produjo esa
pulsación. Con fC = 1 en todas partes coincide exactamente con J_SC,max del
absorbedor. Si el apilamiento se ha invertido desde entonces, fC(x) se invierte con
él, de modo que el contacto que describe sigue siendo el mismo contacto.

### Sesiones

**Nuevo** borra todos los datos introducidos y empieza una sesión nueva, después de
ofrecer guardar la actual. **Deshacer** y **Rehacer** (Ctrl+Z, Ctrl+Y) recorren los
últimos cinco cambios en un campo (un número, una opción de una lista, una casilla),
y cada uno muestra primero el campo, cambiando a su pestaña. Cargar o guardar
archivos no es un paso, y borra el historial.

"Guardar sesión..." escribe el apilamiento, cada material añadido en tiempo de
ejecución con sus vectores de n y k incrustados, y los ajustes de las pestañas de
IQE y del modelo de colección, en un único archivo `.oqe`. Guardar solo el
apilamiento dejó de ser suficiente: un número depende ahora también del método de
fracción absorbida, de la fuente de la transmitancia, de la interfaz rugosa y su
σ, de si la capa de salida es una lámina incoherente, de qué capas podía mover el
ajuste a la reflectancia y entre qué límites, y de qué modelo de colección se
cargó con qué parámetros.

Los materiales creados en tiempo de ejecución se incrustan en vez de referenciarse,
porque un resultado de Kramers-Kronig o un absorbedor con la banda prohibida
desplazada existen solo en memoria y un proyecto que se limitara a nombrarlos no
volvería a abrirse en otro sitio.

Los archivos de proyecto antiguos con extensión `.tmmproj` siguen abriéndose, ya
que lo que identifica a un proyecto es el campo de formato que lleva dentro y no
su nombre. Un nombre escrito sin extensión se guarda como `.oqe`, en vez de como
un archivo que el diálogo de apertura no mostrará. La carga tolera secciones ausentes, así que los
proyectos de una versión anterior siguen abriéndose, e informa de los archivos de
EQE que se hayan movido desde entonces en vez de fallar.

Un proyecto también guarda el análisis de rugosidad por SEM: la
propia imagen, incrustada, con la calibración de su barra de escala, las
interfaces trazadas y cada ajuste de esa ventana, de modo que la rugosidad que se
le dio a un apilamiento puede rastrearse hasta la micrografía de la que salió.

Un archivo .oqe abierto con doble clic en el Explorador se abre con su pila. "Abrir reciente" lista las ocho últimas sesiones abiertas o guardadas. Todo diálogo de abrir o guardar empieza en la última carpeta usada en la sesión.

Abrir el ejemplo sobre una sesión con trabajo (una pila cambiada desde que se abrió la ventana, o mediciones cargadas) pregunta antes si guardarla. Abrir el ejemplo o una sesión guardada actualiza también la lista de capas de la pestaña IQE, aunque sea la que está al frente; antes conservaba las capas de la pila anterior hasta visitar otra pestaña. Una sesión nueva abre una ventana nueva, así que nunca tuvo este problema.

### Tf, la transmitancia del apilamiento frontal

La tabla de óptica informa dos promedios pesados con AM1.5:

```
T_front   fracción de la luz incidente que llega al absorbedor
Tf        = T/(1 − R) del apilamiento frontal, es decir la fracción de la luz no
            reflejada que llega al absorbedor
```

Ambos salen de un apilamiento truncado: las capas 0 hasta el absorbedor, con el
absorbedor convertido en el medio de salida semiinfinito.

#### Por qué el absorbedor es semiinfinito, y no el apilamiento completo

Esta es la elección peor entendida de toda la herramienta, así que merece la pena
exponerla por completo.

Tf responde a una sola pregunta: **de la luz que no se refleja, qué fracción cruza
la última interfaz frontal y entra en el absorbedor.** Eso es una propiedad solo
del apilamiento frontal. Queda fijada en cuanto la luz ha entrado en el
absorbedor, y nada de lo que ocurra después puede cambiarla.

Calcularla sobre el apilamiento completo respondería a otra pregunta. El
apilamiento completo contiene el contacto posterior, que suele ser un espejo
metálico. La luz que cruza hacia el absorbedor, lo atraviesa, se refleja en la
parte de atrás y vuelve se cuenta otra vez a la salida. El número resultante
mezcla dos hechos físicos independientes: lo bien que el apilamiento frontal acopla
la luz hacia dentro, y lo bien que el contacto posterior la devuelve. Dividir la
EQE por esa mezcla atribuiría parte del comportamiento del reflector posterior al
apilamiento frontal, y haría que Tf dependiera del espesor del absorbedor, de su
coeficiente de absorción y de la reflectividad de una capa a la que la luz todavía
no ha llegado.

Hacer el absorbedor semiinfinito elimina exactamente esa contaminación. Un medio
semiinfinito no tiene frontera lejana, así que no vuelve nada:

- cada fotón transmitido a través de la última interfaz frontal se cuenta una vez,
- el espesor propio del absorbedor no puede entrar, ya que no hay una segunda
  interfaz que fije una fase,
- las capas que están detrás no pueden entrar, ya que no están en el apilamiento
  truncado.

Las constantes ópticas del absorbedor siguen importando, y deben hacerlo. Los
coeficientes de Fresnel en la interfaz final dependen del índice complejo a ambos
lados, así que la fracción que se acopla depende de la n y la k del absorbedor. Lo
que se excluye es solo lo que ocurre *después* de acoplarse.

Esta elección tiene un coste real, y la herramienta es explícita al respecto. Como
se excluyen las capas detrás del absorbedor, Tf ignora la absorción parásita en el
contacto posterior, que en una celda con respaldo metálico puede ser importante.
Por eso la pestaña de IQE ofrece una segunda construcción, `(1 − R − T) − A_par`,
donde A_par es la absortancia modelada de todas las capas que no son el absorbedor
tomada del cálculo completo. Esa forma sí contabiliza la parte de atrás, al precio
de depender del modelo entero y no solo del frente. Ninguna es universalmente
correcta:

| Construcción | Contabiliza la parte de atrás | Depende del espesor del absorbedor | Úsela cuando |
|---|---|---|---|
| `(1 − R − T)·Tf` | no | no | la parte incierta es el apilamiento frontal, o quiere una sola Tf compartida por todos los dispositivos |
| `(1 − R − T) − A_par` | sí | sí | el contacto posterior absorbe de forma apreciable, y se confía en el apilamiento completo |

Dos consecuencias que conviene recordar. **Tf no puede depender del espesor propio
del absorbedor**, así que ajustar solo el absorbedor da un espesor por dispositivo
pero una sola Tf para todo el conjunto. Y **una interfaz rugosa detrás del
absorbedor cambia la R medida pero no Tf**, porque esa interfaz no existe en el
apilamiento truncado; la herramienta lo dice en la pestaña de IQE en vez de
descartarlo en silencio.

---

## 2. Barrido de espesor

Los controles ocupan una columna a la izquierda, un tercio del ancho, y el gráfico
del resultado ocupa el resto.

Barre uno o dos espesores de capa e informa la J_SC,max de la capa activa. Las dos
cajas de rango son marcables. Con una marcada el resultado es una curva de
J_SC,max frente al espesor de esa capa, con el máximo señalado; con las dos, una
superficie sobre ambas, dibujada como mapa de calor o en 3D.

Cada caja se abre a la mitad del espesor propio de la capa a cada lado de él, con
el paso fijado para dar 25 puntos, y el apilamiento viene de la pestaña Definición
del apilamiento sin que haya que cargarlo a mano. Un TMM completo por punto de la
malla, así que un barrido de dos capas de 25 por 25 cuesta 625 cálculos. Exporta
la malla como tabla.

Optimizar aquí el espesor de un absorbedor refleja solo la óptica. Supone que se
colecta cada fotón absorbido, que es exactamente la suposición que la pestaña
fC(x) existe para relajar.

---

## 3. IQE / Eficiencia de colección

Toma espectros de EQE medidos y extrae parámetros de colección de carga,
siguiendo el análisis de IQE de Taretto.

### Dónde están los controles

No hay un panel Thickness fit aparte. La R ajustada,
y la T cuando se ajustó, se dibuja en el gráfico de medidas de arriba a la derecha
como una banda ancha y pálida bajo la curva medida, con su RMSE en la leyenda. La
columna derecha contiene el cuadro del bandgap y el cuadro **Ventanas de ajuste**.
Arriba está Rangos automáticos y debajo un grupo por región: bajo la
banda prohibida (Urbach), absorción débil y absorción fuerte. Los límites de cada
grupo aparecen solo al desmarcar Rangos automáticos. **No usar la misma ventana
para todos los dispositivos** solo se puede marcar con Rangos automáticos marcado,
porque una ventana escrita a mano vale para todos los dispositivos. Los campos en
nm admiten números enteros.

**Ejecutar análisis** y los botones que actúan sobre sus resultados (aplicar el
espesor ajustado al apilamiento, la incertidumbre de las constantes ópticas, las
exportaciones) están en una barra bajo la página, de modo que siguen a la vista
mientras la página se desplaza. Tras una ejecución la página se desplaza hasta los
resultados.

La tabla de resultados muestra en negrita fC(0) de la extrapolación frente a
α⁻¹, ⟨fC⟩ y f_path. Las notas del análisis y las advertencias del ajuste se
escriben bajo la tabla.

El panel de mediciones tiene dos columnas: los botones y la lista de dispositivos
a la izquierda, y a la derecha una gráfica de todas las EQE, R y T cargadas hasta
ese momento, dibujadas como fracciones tras pasar por la misma prueba de
porcentaje o unidad que aplica el análisis. Un nombre de archivo en una tabla no
es prueba de que el archivo se haya leído como se pretendía, y los tres fallos que
esto detecta, una columna de reflectancia mal elegida, un espectro en porcentaje
junto a otro en fracciones, y un archivo asociado que no cubre toda la EQE, antes
aparecían mucho más tarde como una IQE sin sentido.

Bajo esos botones hay dos selectores, uno que dice cómo se midió R y otro cómo se
midió T. Sustituyen al selector único que estaba bajo el elegidor de columna de
reflectancia, donde se leía como una propiedad de esa columna y no de la medición.
Un espectro especular no puede aportar el total que necesita el denominador de la
IQE, así que se le vuelve a sumar la parte difusa modelada y el análisis lo dice
en sus notas; esa suma se omite cuando el espectro vino del modelo y no de un
instrumento.

El elegidor de columna de reflectancia está desactivado salvo que algo de lo
cargado sea un `.log` de instrumento leído por nombre de columna, ya que ese es el
único caso que gobierna. Un dispositivo que no lo sea muestra el nombre del
archivo del que se asoció su R, o dice que no hay ninguno y que el modelo la
suministrará.

La sección de rugosidad de interfaz forma parte de la caja de capas a ajustar, bajo
las filas de capas: el menú de la interfaz en su propia línea, lo bastante ancho para sus
etiquetas, y después σ y Lc lado a lado. El intervalo de longitudes de onda del análisis tiene
su propio par de campos justo encima de las capas; siguen el intervalo de la pestaña de
definición de la pila hasta que se editan aquí, y entonces se guardan con el proyecto. La caja de rugosidad de interfaz estaba justo debajo de la lista de capas, en la
misma columna. La rugosidad y el espesor de capa son degenerados frente a una
reflectancia, así que la que se fije primero decide lo que salga para la otra, y
las dos pertenecen a un mismo recorrido de lectura.

La R ajustada, y la T cuando se ajusta, se dibuja en el gráfico de medidas de arriba
a la derecha sobre la curva a la que se ajustó, con su RMSE en la leyenda. Todos los
números que informa esta pestaña descansan sobre ese espesor, así que lea la banda
antes de leer fC: un desplazamiento constante, una banda que falla y una franja
corrida en longitud de onda se ven ahí. El coste del ajuste en la tabla de resultados
es un número para un espectro entero, y la pestaña del apilamiento óptico dibuja otro
apilamiento: el del editor al espesor escrito en él, no el que este análisis ajustó
para este dispositivo.

De dónde viene T cuando ningún archivo la suministra lo dice un selector `Fuente
de la transmitancia:` dentro de la caja del modelo óptico: un dispositivo opaco,
T = 0, o T modelada a partir del apilamiento. Lo opaco es la opción por defecto.
La caja aparte de "Transmitancia medida" que antes llevaba esto también cargaba un
único archivo T compartido; seleccionar todas las filas de la tabla y asociar un
archivo hace el mismo trabajo y deja registrado qué archivo era. Un proyecto
antiguo que nombre un archivo compartido lo sigue usando.

### Cargar mediciones

**Un archivo, las dos mitades.** Un `.log` de EQE lleva tanto la EQE como la
reflectancia especular medida (RS). La reflectancia es a lo que se ajusta el
modelo óptico y la EQE es lo que consume el análisis de colección, así que las
mitades óptica y eléctrica describen con seguridad la misma medición. Esto sigue
siendo lo predeterminado, y es la razón por la que la columna de reflectancia del
archivo de EQE se prefiere a cualquier cosa asociada por separado.

**Cualquier otro archivo delimitado.** "Añadir archivos de EQE..." también acepta
`.dat`, `.csv`, `.txt`, `.tsv` y `.asc`. Esos no llevan convenios acordados, así
que abren un elegidor de columnas en vez de adivinarse en silencio. El lector:

* encuentra el bloque de datos como la racha más larga de filas numéricas con un
  número de columnas consistente, de modo que un preámbulo que contenga números no
  se convierta en datos. El formato `.log` necesita exactamente esto: tiene una
  fila `Zero Offset:` de cuatro valores veinte líneas por encima de la tabla real.
* toma como cabecera la última línea de texto antes de ese bloque, si la hay, y
  numera las columnas si no.
* acepta separación por coma, tabulador, punto y coma o espacios, y trata `#`,
  `%`, `//`, `;`, `!` y `'` como marcadores de comentario.
* lee el archivo sea cual sea el programa que lo escribió: UTF-8 con o sin
  marca de orden de bytes, que es lo que escriben el "CSV UTF-8" de Excel y la
  exportación CSV de esta herramienta; UTF-16, que es el "Texto Unicode" de Excel;
  y Windows-1252. Una coma decimal se lee como punto decimal en un archivo
  separado por punto y coma o por tabulador (`0,85`), que es como lo guarda un
  Excel en español o en alemán.
* adivina qué columna es cuál por el nombre, primero las coincidencias exactas.
  Ese orden importa: el formato `.log` tiene `CH3-Reflectance` en la columna 3 y
  la `RS` calibrada en la columna 8, y recorrer de izquierda a derecha elige el
  canal crudo del detector.

**Las unidades se detectan y se muestran.** Una abscisa que caiga
enteramente entre 0.3 y 10 se lee como energía de fotón en eV y se convierte a nm;
una ordenada cuyo máximo supere 1 se lee como porcentaje y se divide por 100.
Ambas conjeturas se muestran como casillas que usted puede corregir, y la tabla de
vista previa muestra los números **convertidos**, porque una EQE de 0.62 y una EQE
de 62 parecen las dos razonables en un eje que se autoescala. Dos casos en los que
la conjetura falla y la vista previa es el único aviso: un espectro que nunca
supera el 1%, y una medición confinada más allá de 1240 nm cuyos valores en eV
parecen longitudes de onda.

**Archivos de R y T por separado.** "Asociar R a los seleccionados..." y "Asociar T
a los seleccionados..." dan a dispositivos concretos una reflectancia o una
transmitancia medidas en otro sitio, que es lo que hace falta cuando R y EQE salen
de instrumentos distintos. Seleccionar varios dispositivos y asociar un archivo lo
aplica a todos ellos. La tabla de Mediciones nombra la fuente de cada dispositivo,
así que qué reflectancia usó un dispositivo se ve en vez de inferirse, y
"Desasociar R y T" devuelve la selección a los ajustes generales de la pestaña.

**La malla de la EQE es la malla.** Todo lo asociado se interpola a las longitudes
de onda de la EQE, ya que la IQE se forma por punto de EQE y no tiene otro sitio
donde vivir. Si un archivo asociado se midió en una malla más gruesa, la
resolución extra del resultado es interpolación y no medición. Donde un archivo
asociado no cubre toda la EQE, esos puntos se **descartan** en vez de rellenarse
manteniendo plano el valor del extremo: perder puntos se ve en la línea de estado,
una reflectancia inventada no.


No hay botón **Interpolar x2**: toda ventana automática ya
abarca 50 nm, y la interpolación solo ayudaba a las ventanas fijadas a mano. Una sesión
guardada con dispositivos interpolados se sigue abriendo en esa malla y lo indica
en la tabla de dispositivos. Lo que sigue explica cómo se hacían esos puntos.

Conviene saber a qué ajustes puede ayudar esto, porque la expectativa obvia es
equivocada. Toda ventana automática de esta herramienta debe cubrir 50 nm de
espectro y no un número fijo de puntos, así que su mínimo se calcula de la malla
y se duplica cuando la malla se parte a la mitad: una cola sub-gap de 40 nm de
ancho mide 40 nm con cualquier paso, y un ajuste que falló por falta de rango
sigue fallando. A lo que ayuda la interpolación es a una ventana fijada a mano,
que solo pide tres puntos dentro del rango que usted escribió y puede contener
muy pocos en una malla gruesa. Una ventana de 21 nm de ancho tiene dos puntos
con un paso de 10 nm y cuatro después de interpolar.

La EQE se interpola entre los logaritmos de los valores medidos y no entre los
valores. En la cola sub-gap la EQE es una exponencial en la energía del fotón,
que es todo el contenido de un ajuste de Urbach, y una recta trazada entre dos
puntos de una exponencial queda por encima de ella: interpolar linealmente
curvaría la cola y sesgaría la energía que se lee de su pendiente. Sobre una
cola sintética la regla logarítmica es exacta donde una lineal se desvía un
8.8%. R y T se interpolan linealmente, porque ninguna es exponencial, y los
puntos medidos vuelven sin cambios en vez de pasar por una ida y vuelta.

Los puntos interpolados no son mediciones independientes. Una regresión a través
de ellos conserva la misma pendiente e informa un error estándar menor del que
los datos sostienen, así que todo dispositivo que los lleve lo dice en la tabla,
en las notas del análisis y en la cabecera de cada exportación.

### A qué se ajustan los espesores

El selector "Ajustar a:" elige qué espectros medidos usa el ajuste de espesor:
reflectancia, transmitancia, o ambas. Lo que no se ajusta se sigue modelando, así
que un dispositivo medido solo en transmisión se ajusta con T y su R viene del
TMM. Pedir un ajuste contra un espectro que nunca se suministró es un error y no
un recurso silencioso, porque de otro modo el ajuste correría contra nada,
devolvería el espesor inicial e informaría un coste de cero, que se lee como un
ajuste perfecto.

**Cuando se usan las dos, cada una lleva el mismo peso total** sin importar con
qué densidad se muestreó. Sin eso, una R de 120 puntos y una T de 20 se
combinarían seis a uno y el resultado sería un ajuste a R con un rumor de T
dentro. Un ajuste de un solo conjunto de datos se deja como la simple suma de
cuadrados que siempre fue: reescalarlo sería inofensivo en principio, ya que el
mínimo no se mueve, pero L-BFGS-B se detiene con cambios absolutos en la función
objetivo y reescalar desplazaría en silencio espesores que ya están informados.

**Por qué la elección importa más de lo que parece.** En un apilamiento de prueba
semitransparente, el coste de la reflectancia como función del espesor del
absorbedor tiene **cuatro** mínimos locales (210, 298, 420 y 616 nm) mientras que
el coste de la transmitancia tiene **uno**. Los dos tienen su mínimo global en los
420 nm verdaderos, así que ninguno está mal, pero un optimizador local iniciado a
90 nm de distancia converge a 298 nm con R y a 420 nm con T o con R y T juntas. La
reflectancia es oscilatoria en el espesor; la transmitancia está gobernada por αd
y no lo es. Si solo dispone de R, use el barrido del paisaje de coste antes de
confiar en un espesor ajustado, y empiece el ajuste cerca de la respuesta.

### Probar otros materiales

La ventana Ajuste R / T tiene el mismo botón: ordena los n,k de una capa según el
ajuste a la R o la T importadas allí, y una ventana de ajuste con una sola capa ajustable
tiene esa capa marcada desde el principio.

**Probar otros materiales...**, junto a las capas a ajustar, cambia los n,k de
una capa por cada uno de un conjunto y los ordena según el ajuste de la
reflectancia o la transmitancia, sin pasar por la pestaña de la pila con cada
candidato. Elija la capa y el rango de espesor en que ajustarla. Al
abrir, quedan marcados los conjuntos del mismo material de la capa, también
cuando la pila la nombra con un nombre corto como ITOM, y la lista
puede filtrarse y marcarse a mano. Para cada conjunto se ajusta el espesor de la
capa a cada dispositivo cargado con los ajustes de esta pestaña (espectro a
ajustar, rugosidad, errores de medición), junto con las demás capas marcadas
para ajustar, partiendo de los espesores de la pestaña de la pila. La tabla
ordena los conjuntos por el RMSE entre el espectro modelado y el medido, en
puntos porcentuales y promediado sobre los dispositivos, con el espesor ajustado
al lado. **Usar este material** escribe el conjunto elegido y su espesor en la
pestaña de la pila; vuelva a ejecutar el análisis para recalcular la IQE con él.

Lea la clasificación como un cribado, no como un veredicto. Un espesor libre
absorbe parte de unos n,k equivocados, conjuntos separados por unas décimas de
punto no se distinguen con la medición, y un conjunto que se detiene en el borde
de su rango puede ganar solo porque el rango termina allí; la tabla lo indica.
Buscar en todo el rango de cada capa ajustada está disponible pero desactivado
por defecto: con el absorbente también reajustado, llevó una perovskita de
630 nm a su orden de franja de 830 nm con cada ITO probado, lo que ordena el
orden de franja y no el material.

### Por qué se divide la EQE

Se informan dos curvas de IQE para cada dispositivo.

**Dispositivo completo**, sin necesidad de modelo óptico alguno:

```
IQE(λ) = EQE(λ) / (1 − R − T)
```

**Capa activa**, por uno de tres métodos, elegido con el selector "Método de IQE:":

```
`rt_apar`   IQE_al = EQE / (1 − R − T − A_par)      recomendado
`rt_tf`     IQE_al = EQE / [(1 − R − T) · Tf]
`tf`        IQE_al = EQE / Tf                       se conserva para reproducir resultados antiguos
```

A_par es la absortancia modelada de todas las capas distintas del absorbedor,
sumada. Restarla de la (1 − R − T) medida deja los fotones absorbidos en el propio
absorbedor. Este es el más directo de los tres: no necesita ninguna aproximación
semiinfinita, y a diferencia de Tf también cuenta las capas que están *detrás* del
absorbedor, que en una celda con respaldo metálico es donde se asienta buena parte
de la pérdida parásita.

**A_par lleva la componente dispersada de forma automática.** Cuando hay una
interfaz rugosa activada, el modelo de rugosidad ya ha redistribuido el flujo no
especular entre las absortancias por capa antes de que se sumen, así que la luz
acoplada de forma difusa se cuenta donde se absorbe en vez de descartarse.

Los tres métodos no dan la misma respuesta, y la diferencia no es lo bastante
pequeña como para ignorarla. El que hay que preferir es `rt_apar`: es el único que
resta explícitamente la absorción parásita, así que es el único cuya IQE de capa
activa no puede inflarse con luz que se llevaron las otras capas.

El denominador de las formas de capa activa es la **fracción absorbida**: de cada
fotón incidente, la fracción que acaba absorbida en el propio absorbedor.

Los dos factores se componen sin contar dos veces la reflexión:

- (1 − R − T) usa la R y la T medidas del propio dispositivo, convirtiendo la EQE
  de "por fotón incidente" a "por fotón absorbido en cualquier parte del
  dispositivo".
- Tf, normalizada como T/(1−R) del apilamiento frontal, convierte eso a "por fotón
  absorbido en el absorbedor", que es lo que requiere la deducción de la lámina.

El convenio más antiguo, EQE/(1−R−T) a secas, atribuye toda la luz absorbida al
absorbedor, así que la absorción parásita en los electrodos y las capas
transportadoras infla esa fracción y deprime la IQE, de forma dependiente de la
longitud de onda.

**Fuente de la transmitancia.** T puede venir de tres sitios: `Dispositivo opaco
(T = 0)`, un `archivo de T medida`, o `Modelar T a partir del apilamiento`. Lo
último ejecuta el TMM completo con los espesores ajustados y la rugosidad propios
de ese dispositivo, así que la T modelada es consistente con la Tf modelada en vez
de ser una conjetura independiente. Úselo para un dispositivo semitransparente sin
espectro medido, donde suponer T = 0 sería peor que confiar en el modelo óptico
que ya ha ajustado.

### Qué se extrae

Con α tomada de la propia k tabulada del absorbedor:

| Régimen | Relación | Da |
|---|---|---|
| Absorción fuerte, α⁻¹ ≪ d | IQE ≈ fc(0) + fc′(0)·α⁻¹ | fc(0), fc′(0) |
| Absorción débil, αd ≪ 1, paso 1 | 1 − R − T ≈ A_par + f_path·α·d | f_path, A_par |
| Absorción débil, αd ≪ 1, paso 2 | EQE ≈ f_path·⟨fc⟩·α·d | ⟨fc⟩, la eficiencia media de colección |
| Cola sub-gap | ln(IQE) lineal en E, pendiente 1/E_U | energía de Urbach |

**Cada ventana se encuentra con una búsqueda.** Se ajusta toda racha contigua de
al menos la longitud mínima y gana la de menor error estándar residual. El R² no
se usa para elegir, porque no se puede comparar entre ventanas de distinta
anchura: vea "La barra de error de fc(0)" más abajo. Cada búsqueda tiene sus
propios límites físicos. La ventana de absorción fuerte queda por debajo de
α⁻¹ = d/2, donde vale el desarrollo a primer orden, y usa solo puntos con
A_par/A_act por debajo del límite fijado junto a las gráficas (10% por defecto).
Su pendiente puede tener cualquier signo. La ventana de absorción débil se
detiene en α·d = 0.3, un límite que sigue al espesor del absorbedor. La ventana
de Urbach queda por debajo de la Eg,PV medida, sin el hombro suave bajo el borde.

**La ventana más corta sigue a la malla de medición, para las dos magnitudes fc.**
Una ventana de cinco puntos significa algo distinto en cada malla: con un paso de
10 nm cubre 40 nm de espectro y es una característica real, con 1 nm cubre 4 nm,
que es más estrecho que cualquier estructura que contenga una curva de EQE y se
ajusta con un R² por encima de 0.99 solo con ruido. Como la búsqueda se queda con
la ventana que mejor ajuste, la ventana más corta permitida es por donde entra una
respuesta espuria, así que se fija a partir del paso en vez de ser una constante:

```
puntos mínimos = ceil(50 nm / paso), nunca por debajo de 5
```

| paso de medición | ventana más corta |
|---|---|
| 10 nm | 5 puntos |
| 5 nm | 10 puntos |
| 2 nm | 25 puntos |
| 1 nm | 50 puntos |

Una ventana cubre por tanto siempre al menos 50 nm de espectro. El paso es el
espaciado mediano de las longitudes de onda medidas, así que una malla de
instrumento que derive (los registros incluidos varían entre 4.92 y 5.08 nm) se
sigue leyendo como 5 nm. El número usado se informa en la línea de estado después
de cada ejecución.

Si una banda tiene menos puntos de los que pide la regla, el mínimo se relaja a lo
que quepa y el ajuste lo dice en vez de no devolver nada. La banda de absorción
débil es a la que esto se aplica normalmente, porque es estrecha y una malla de
medición de 5 nm le deja pocos puntos. La relajación aparece como una advertencia
del ajuste.

Esto vale para los ajustes de absorción fuerte y débil, los dos que producen una
fc. La ventana de absorción fuerte necesita al menos 75 nm de espectro,
15 puntos con un paso de 5 nm. Las búsquedas de la ventana de Urbach y de
Tauc usan un mínimo fijo de cinco puntos.

**Varios dispositivos comparten una ventana**. Con dos o más dispositivos
cargados, cada análisis ajusta todos ellos en la misma ventana, de modo que su
fC(0), su longitud de colección y su energía de Urbach se comparan sobre la misma
parte del espectro. La ventana se elige entre las que los
dispositivos encuentran por sí mismos: cada candidata se aplica a todos los
dispositivos y gana la de menor dispersión relativa total, donde la dispersión de
un dispositivo en una candidata se compara con su dispersión en su propia ventana
(el error estándar de la regresión para los ajustes de absorción fuerte y de
momento, 1 − R² para los de absorción débil y de Urbach). Una candidata que da a
algún dispositivo una respuesta no física, una fC(0) fuera de [0, 1] o una energía
de Urbach negativa, se descarta. Las notas del ajuste dicen "common window, shared
by all N devices". Marque **No usar la misma ventana para todos los dispositivos**
para ajustar cada dispositivo en su propia ventana.

**Una ventana también se puede fijar a mano.** Desmarque **Rangos automáticos**
en el cuadro Ventanas de ajuste y aparecen los límites de cada región, cada uno en
la unidad del eje de su panel: la ventana de Urbach en eV, la de absorción débil
en cm⁻¹ de α, y las dos de absorción fuerte en nm, de α⁻¹ y de ⟨x⟩. Un par de
límites cuenta cuando el superior está por encima del inferior. Los valores
escritos se conservan al volver a marcar Rangos automáticos, así que los dos
resultados se pueden comparar.

Una ventana fijada a mano sustituye a la búsqueda. Se ajustan todos los puntos que
hay dentro, con los filtros de signo, de calidad y de A_par/A_act apagados. Una
ventana con menos de tres puntos se informa con el número de puntos que contiene,
y no se ajusta ninguna recta.

**Cada panel muestra la ventana que usó su ajuste**, sombreada en el color del
dispositivo, con ese tramo de la recta dibujado continuo y la extrapolación en
trazos. Una ventana que no cae bajo los puntos que dice describir se ve entonces
en vez de deducirse, tanto si fue buscada como si fue escrita.

**El ajuste de absorción débil se lee en dos pasos sobre una misma ventana.**
El absorbedor toma f_path·α·d de la luz incidente, siendo f_path el aumento del
camino óptico de la pila, así que 1 − R − T frente a α es una recta, A_par +
f_path·α·d: su pendiente dividida por d es f_path y su ordenada en el origen es la
absorbancia parásita media A_par, que tiene que ser positiva. La EQE es esa luz
absorbida multiplicada por la colección media, así que la EQE frente a α es una
recta por el origen, f_path·⟨fc⟩·α·d, y ⟨fc⟩ es el cociente de las dos pendientes.
Dividir la pendiente de la IQE solo por d metería f_path (de 1,6 a 2,1 en el dispositivo incluido) dentro de ⟨fc⟩. Se ajusta
la EQE y no una IQE porque toda IQE divide la EQE por una absorbancia que a su vez
crece con α. Las dos pendientes y A_par tienen que ser positivas. Cuando alguna no
lo es, el panel y los avisos del ajuste lo dicen: cambia la ventana a mano, y si
ninguna ventana sirve, las constantes ópticas o el modelo no se aplican a la
muestra estudiada.

El ajuste necesita dos salvaguardas más. Los puntos por debajo de un nivel de
ruido de la EQE se descartan, y una ventana debe abarcar al menos un factor de dos
en α. Por debajo de la banda prohibida la k tabulada se aplana, así que α deja de
cambiar mientras la EQE sigue cayendo, y un puñado de puntos que abarcan casi
ningún rango en α ajustará una recta con un R² alto y devolverá un ⟨fc⟩
inverosímilmente grande. El ajuste señala además un ⟨fc⟩ por encima de 1.

**La ventana de Urbach.** Se ajusta toda racha contigua de al menos 5 puntos por
debajo de la Eg,PV medida y gana aquella cuya R esté más cerca de 1. Primero se
deja fuera un desplazamiento fijo por debajo de la banda prohibida: la cola es
exponencial solo bastante por debajo del borde, y el hombro redondeado justo
debajo de él sesgaría E_U hacia arriba.

fc(0) es la eficiencia de colección de los portadores generados en la cara
frontal; fc′(0) es lo rápido que se degrada con la profundidad. El semáforo
puntúa tres condiciones de sensatez: 0 ≤ fc(0) ≤ 1, fc′(0) < 0, y
10 meV < E_U < 40 meV.

**La ventana de absorción fuerte**. Queda por debajo de
α⁻¹ = d/2, y entre las ventanas que ajustan estadísticamente igual de bien que la
mejor, gana la centrada más cerca de α⁻¹ = d/4. Pasado d/2 el desarrollo a primer
orden deja de valer y la curva se dobla.

No hay un límite inferior fijo en α⁻¹. Los puntos cercanos a α⁻¹ = 0 suelen ser inservibles por otra razón: a
longitudes de onda cortas absorben el contacto frontal y las capas de transporte,
y allí la IQE es la EQE medida dividida por una absortancia que el modelo óptico
tuvo que repartir entre las capas. Por eso la búsqueda usa solo puntos donde
A_par/A_act, la luz absorbida fuera del absorbedor sobre la absorbida en él, está
por debajo del límite de **Sombrear en rojo donde A_par/A_act >** (10% por
defecto). Desmarcado, cualquier punto puede entrar en la ventana. Un cambio del
límite se aplica desde el siguiente Ejecutar análisis. En el ejemplo incluido la
ventana pasa de 100-140 nm (10 puntos) a 65-176 nm (25 puntos), y fC(0) de 0.946
a 0.933 frente a un valor real de 0.940.

La pendiente puede ser positiva o negativa. Una IQE que sube cerca de la cara
frontal es posible (por ejemplo con una capa muerta en el contacto posterior), y
el ajuste informa su signo tal como sale.

**El ajuste acota la ordenada al origen en 1.** Las ventanas cuya recta
extrapola por encima de 1 se rechazan antes de considerar siquiera el R². Dentro
de los modelos de transporte que implementa esta herramienta, un fotón absorbido
puede entregar como mucho un portador colectado, así que una ordenada al origen
por encima de 1 queda fuera de lo que cualquiera de ellos puede describir y la
ventana que la produjo no es una respuesta útil. Eso se aplica como rechazo y no
como una regla para desplazar la ventana más afuera, porque la dirección que
corrige una violación depende de la curvatura de esa curva de IQE en concreto.

Si nada dentro del rango permitido cumple la cota, se devuelve la ventana que
menos la viola junto con un mensaje. Ese caso señala al modelo óptico y no al
ajuste, y lo que hay que revisar es la definición del apilamiento.

La ventana usada se informa para cada dispositivo.

### El eje de profundidad de generación: α⁻¹ y ⟨x⟩

El ajuste de absorción fuerte extrapola la IQE a cero a lo largo de un eje de
longitud. Cuál longitud no es arbitrario, y α⁻¹ no es la respuesta exacta.

![Generación a través del absorbedor de ejemplo incluido, sumada entre 350 y 800 nm, con la profundidad media ⟨x⟩ señalada. Esto lo calcula el mismo solucionador que usa el análisis.](figure:generation)

Lo que es la IQE, para una función de colección que varía con la profundidad, es
el promedio de fc sobre el absorbedor pesado con la generación:

```
IQE(λ) = ∫ fc(x)·G(x,λ) dx  /  ∫ G(x,λ) dx
```

Desarrolle fc alrededor de la cara frontal, fc(x) ≈ fc(0) + fc′(0)·x, y la
integral se colapsa:

```
IQE(λ) ≈ fc(0) + fc′(0)·⟨x⟩(λ),      ⟨x⟩ = ∫ x·G dx / ∫ G dx
```

Así que la variable en la que la IQE es lineal, a primer orden, es el **primer
momento del perfil de generación**. Nada en esa deducción menciona α.

α⁻¹ entra como un caso particular. Para un absorbedor semiinfinito sin
interferencia y sin espejo posterior, G ∝ α·e^{−αx} y ⟨x⟩ = 1/α exactamente.
Representar frente a α⁻¹ es por tanto representar frente a ⟨x⟩ de una lámina que
no se parece a una celda solar de película delgada. La herramienta calcula ⟨x⟩ a
partir del propio perfil de generación del TMM y dibuja las dos series en un mismo
eje de longitud, círculos llenos para α⁻¹ con un ajuste a trazos, cuadrados
huecos para ⟨x⟩ con un ajuste punteado.

**Dónde coinciden y dónde no.** Las dos coinciden estrechamente dondequiera que
α⁻¹ sea pequeño frente al espesor, lo que cubre la mitad fuertemente absorbida del
espectro. Se separan en la cola: ⟨x⟩ está acotado por el absorbedor y se asienta
cerca de d/2 porque la generación se reparte por toda la capa y la profundidad
media deja de moverse, mientras que α⁻¹ no está acotado y llega a cientos de
micrómetros por debajo de la banda prohibida. Ese número es una afirmación sobre
una lámina infinitamente gruesa, no sobre el dispositivo.

**Qué le hace a la respuesta.** Las dos extrapolan al mismo sitio, así que fc(0)
es robusta: reajustar frente a ⟨x⟩ la mueve entre +0.0001 y +0.0063 en los cinco
dispositivos, bastante dentro de la sistemática de la ventana. fc′(0) no lo es:
cambia entre un 10 y un 45%, porque ⟨x⟩ comprime el eje respecto de α⁻¹ y la
pendiente tiene que empinarse para compensar. El mismo patrón que la incertidumbre
de las constantes ópticas, y por la misma razón: una ordenada al origen leída en
cero es insensible a cómo se escale la abscisa y una pendiente no.

**El ajuste sigue usando α⁻¹.** ⟨x⟩ se informa al lado para que el tamaño de la
aproximación sea visible, y nada de lo ya publicado se mueve. La respuesta con ⟨x⟩
se ajusta con exactamente la misma búsqueda de ventana, así que una diferencia
entre las dos es una diferencia de abscisa y no de método.

Las dos aparecen en columnas contiguas de la tabla resumen, `fc(0) vs α⁻¹` junto a
`fc(0) vs ⟨x⟩` y lo mismo para la pendiente, cada una con su propio término
sistemático. La gráfica muestra lo mismo como dos paneles apilados que comparten
un eje x, α⁻¹ arriba y ⟨x⟩ abajo.

**Dispersión.** Con una interfaz rugosa activada, parte del flujo se dispersa y el
modelo de dispersión pliega lo que absorbe dentro de los totales por capa, que no
llevan información de profundidad. Si se dejara fuera, esa luz faltaría por
completo en ⟨x⟩ y lo sesgaría hacia el perfil especular. Se vuelve a meter bajo la
misma suposición que hace el propio modelo de dispersión, un único ángulo efectivo
de propagación, así que dentro de la capa se atenúa como exp(−α·pathF·x) con su
integral fijada a la absortancia que el modelo le asignó. Esto es una aproximación
encima de otra aproximación: un campo difuso real es una distribución sobre
ángulos, y la luz que entra por detrás se trata como la que entra por delante.
Donde la fracción dispersada es pequeña apenas importa; donde es grande, ⟨x⟩
hereda la tosquedad del modelo de rugosidad.

**Exactitud numérica.** El momento es una integral por la regla del punto medio
sobre la propia malla de profundidad del TMM, así que su error cae con el cuadrado
del paso y tiene un solo signo. En la malla predeterminada de 1 nm, ⟨x⟩ supera al
1/α exacto de una lámina de Beer-Lambert en 2 partes en 10⁴ en el extremo
fuertemente absorbido, donde la longitud de atenuación ronda los 19 nm. Medido
frente a la respuesta analítica: 0.36% con un paso de 4 nm, 0.089% con 2 nm,
0.022% con 1 nm, 0.006% con 0.5 nm. Un ⟨x⟩ muy ligeramente por encima de α⁻¹ es
aritmética, no física.

**Una inconsistencia que conviene conocer.** La pestaña fC(x) modela la EQE
integrando una función de colección contra el perfil de generación, y esa
integración todavía usa solo el perfil coherente, sin el canal difuso que se añade
aquí. Las dos discrepan por tanto ligeramente cuando la rugosidad está activada.
Añadirlo allí cambiaría números de esa pestaña, así que se deja deliberadamente
para una versión que lo diga.

### La barra de error de fc(0)

fc(0) suele ser el número que sale de esta herramienta y acaba en un artículo, así
que se informa con una incertidumbre. Se calculan dos contribuciones independientes
y se mantienen separadas, porque dicen cosas distintas y tienen remedios distintos.

**Estadística, `fc(0) stat`.** El error estándar por mínimos cuadrados ordinarios
de la ordenada al origen dentro de la ventana que se usó:

```
se(intercept) = sqrt( s² · (1/N + x̄²/Sxx) )
s² = SSres/(N-2),   Sxx = Σ(x - x̄)²,   x = α⁻¹
```

Esto es cuánto permite moverse la dispersión de los puntos a la ordenada al origen
extrapolada. Fíjese en el término x̄²: la ventana está por debajo de 0.5·d mientras
que fc(0) se lee en α⁻¹ = 0, así que el error crece con la distancia de la ventana
al origen. Ese comportamiento es correcto y es el precio de una extrapolación. Se
reduce midiendo más puntos o con menos ruido.

**Sistemática, `fc(0) syst`.** La mitad del rango de la ordenada al origen sobre
*todas* las ventanas cuyo error estándar residual no sea significativamente peor
que el de la mejor, juzgado con una prueba F sobre el cociente de sus varianzas al
nivel del 5%. Esas ventanas ajustan los datos igual de bien según el criterio con
el que se elige entre ellas, así que la búsqueda no puede afirmar cuál es la
correcta, y su dispersión es la parte de fc(0) que la medición no determina. No se
reduce midiendo más puntos. Se reduce conociendo el espesor del absorbedor lo
bastante bien como para situar la ventana, o corrigiendo la curvatura que hace que
las ventanas lejanas discrepen.

La comparación se hace sobre el error estándar residual y nunca sobre R². El R²
depende de cuánto se dispersen los valores de x, porque la suma total de cuadrados
contra la que se mide crece con esa dispersión, así que una ventana ancha puntúa
mejor que una estrecha con datos idénticos. Seleccionar por R² selecciona por tanto
la ventana más ancha disponible en vez de la que mejor ajusta, que es exactamente
lo que hacía antes de corregirse. El error estándar residual, `s = sqrt(SSres/(N-2))`,
está en las unidades de los datos y es comparable entre ventanas de distinta
anchura. El R² se sigue informando, porque resulta familiar, pero no se decide nada
con él.

Los dos se suman en cuadratura para dar la única cifra ± de la línea de estado. El
término sistemático es habitualmente el mayor de los dos, que es el argumento para
informarlo: citar solo el error de regresión subestima la incertidumbre de fc(0), a
menudo por un factor grande.

El panel de absorción fuerte muestra el total como la barra de error en la ordenada
al origen. La envolvente de las ventanas
admisibles no se sombrea, porque se leería como una banda de confianza; sus dos
bordes están en la tabla de resultados como fc0_lo y fc0_hi.

La misma maquinaria informa un rango para la energía de Urbach y para ⟨fc⟩, ya que
los tres ajustes comparten la búsqueda de ventana. Esos aparecen en la pestaña
Consistencia y no en la tabla resumen.

Ninguna de estas dos cubre el eje x. Las dos suponen que α es exacta. No lo es, y
para eso está la sección siguiente.

**Una ventana lejos del origen.** Cuando el borde cercano de la ventana de
absorción fuerte está a más de tres anchos de ventana de α⁻¹ = 0, fc(0) es una
extrapolación larga. La nota dice cuánto y cita el rango de fc(0)
sobre las ventanas que la búsqueda no pudo distinguir, por ejemplo "extrapolated
3x past a 43 nm window; the 149 tied windows give fC(0) 0.872 to 0.949". Cuando
ese rango está dentro de ±0,05, la nota es gris y fc(0) se usa tal cual. Si es
más ancho, o no hay ventanas empatadas con que comparar (una ventana escrita a
mano), fc(0) se marca en rojo como no respaldado, su línea se atenúa y la
pestaña fC(x) lo usa como restricción ponderada y no rígida. La búsqueda de ventana se
centra en α⁻¹ = d/4, así que en una perovskita la mayoría de los dispositivos
quedan a unos tres anchos, y decide el rango de las ventanas empatadas.

### Incertidumbre de las constantes ópticas

α se calcula a partir de un coeficiente de extinción tabulado, así que el eje
horizontal del ajuste de absorción fuerte lleva el error de esa tabla, y los
mínimos cuadrados suponen que el eje horizontal es exacto. "Incertidumbre de las
constantes ópticas..." en la pestaña de IQE la propaga.

**Cómo.** No se corrige nada analíticamente, porque k no entra en la respuesta por
un solo camino. Fija α en el eje x, y entra también en la matriz de transferencia,
así que cambia Tf, la absortancia parásita, la reflectancia modelada y por tanto el
espesor ajustado. Cada realización perturba las constantes ópticas y vuelve a
ejecutar la cadena entera: reajustar el espesor contra la reflectancia medida de
ese dispositivo, recalcular Tf y la fracción absorbida, formar la IQE, y buscar de
nuevo la ventana de ajuste. La dispersión de las respuestas es la incertidumbre.

Tres perturbaciones, elegidas por lo que representan físicamente:

| Perturbación | Qué representa |
|---|---|
| Error de escala en k | Calibración de la medición que produjo la tabla. Un factor por realización, ya que está correlacionado a lo largo de la longitud de onda. |
| Desajuste del borde de banda | Un desplazamiento rígido del eje de longitud de onda: el material tabulado no es exactamente la película. La pestaña mide ese desajuste contra Eg,PV, así que fíjelo a partir de ahí. |
| Ruido punto a punto | Error de lectura de la tabla. En parte se promedia a lo largo de una ventana. |

**fc(0) y fc'(0) no llevan el mismo error, y esto es lo principal que hay que
sacar del diálogo.** α es proporcional a k, así que escalar k por (1+ε) comprime el
eje x, α⁻¹ → α⁻¹/(1+ε). Ajustar una recta a los mismos valores de y deja entonces
la ordenada al origen exactamente donde estaba, porque se lee en α⁻¹ = 0 y ese
punto no se mueve, y multiplica la pendiente por (1+ε). Así que:

* **fc(0) es invariante** frente a un error de calibración en k. Solo la perturba
  lo que no es un reescalado puro: el desplazamiento del borde de banda, que cambia
  la forma de α(λ), y el espesor reajustado, que mueve los límites de la ventana.
* **fc'(0) hereda el error de calibración uno a uno** como mínimo, y normalmente
  peor, porque un error de escala en k también mueve la ventana sobre la que se
  ajusta la pendiente. fc(0) es mucho menos sensible al mismo error. fc'(0) nunca
  se conoce mejor que la tabla n,k de la que salió.

La consecuencia práctica: citar un solo intervalo para los dos números está mal en
las dos direcciones. Si informa fc'(0), tiene que decir cómo de bien se conoce k.

**Cuando la pendiente no está resuelta.** La dispersión de fc'(0) es a menudo
comparable a la propia fc'(0). El diálogo lo dice y retiene la cifra relativa,
porque un porcentaje de una magnitud indistinguible de cero no significa nada. En
ese régimen tampoco está establecido el signo de la pendiente, así que la
comprobación de consistencia que califica como fallo una fc'(0) positiva no aporta
información. La colección es sencillamente plana sobre la ventana de ajuste.

**No sume esto a `fc(0) syst`.** La búsqueda de ventana corre dentro de cada
realización, así que el intervalo informado aquí ya contiene el término de elección
de ventana. Sumarlos sería contar dos veces, y supondría una independencia que no
se cumple: perturbar k mueve los puntos, lo que cambia qué ventanas son
estadísticamente indistinguibles.

**Dos limitaciones, las dos declaradas en el diálogo.** n se mantiene fija por
defecto, así que el resultado es una cota inferior: n y k están ligadas por
Kramers-Kronig, y una k que sea un 5% baja implica una n que también está mal.
Perturbarlas de forma independiente tampoco es consistente, que es la razón de que
la opción esté desactivada en vez de activada. Y los valores por defecto, 5% y
3 nm, son marcadores de posición, no mediciones. Sustitúyalos por lo que respalden
su propia elipsometría o la publicación de origen, y diga en el artículo cuáles
usó.

**La descomposición.** Marcar la casilla adicional repite la ejecución con una
perturbación activa cada vez, para responder qué medición habría que mejorar. Se
aplican tres advertencias. Los términos no suman el total y no deben sumarse en
cuadratura, porque todos actúan a través del mismo espesor reajustado y la misma
búsqueda de ventana. El orden por debajo del término dominante necesita
realizaciones para significar algo: medido con tres semillas, permutaba libremente
con 50 sorteos y era estable con 200 o más, que es la razón de que el valor por
defecto sea 200. Y los términos que quedan dentro de un 20% uno de otro seguían
empatados incluso con 400 sorteos, así que lea una pareja cercana como un empate.

**Exportación.** "Exportar realizaciones..." escribe todos los sorteos y no solo el
resumen, así que se puede obtener otro cuantil o la correlación entre fc(0) y el
espesor reajustado sin volver a ejecutar nada. La cabecera registra las
incertidumbres supuestas, la semilla y la versión de compilación.

### Barrido de rugosidad

Sigma sigue siendo manual. El barrido la recorre e informa, en cada valor, el RMSE
contra la reflectancia medida, el espesor reajustado, Tf y fc(0). La banda
sombreada marca los valores de sigma cuyo RMSE está dentro del 5% del mejor, que es
el rango que la medición genuinamente no puede distinguir. Informe la dispersión de
fc(0) a lo largo de esa banda como incertidumbre sistemática.

### Paisajes de coste

En la pestaña fC las longitudes (La, d y las demás) se recorren en nm, como se introducen en
la tabla de parámetros, y los campos Desde y Hasta aceptan notación de ingeniería como 1.3e-1.

La misma idea, generalizada. "Paisaje de coste..." en el diálogo de ajuste de
espesor y en la pestaña fC recorre uno o dos parámetros y muestra la superficie que
el ajuste minimiza, en vez del único punto en el que aterriza. Un eje responde a
"¿determinan los datos este parámetro?"; dos responden a "¿se compensan estos entre
sí?".

Lo que importa no es el mínimo sino la región que queda dentro de una tolerancia de
él, dibujada en la gráfica, y cuánto se mueve la magnitud informada a lo largo de
esa región. Esa dispersión es la incertidumbre sistemática que hay que citar. Una
región que cubra más de la mitad de un eje se señala como no determinada, lo que
significa que quien fija la respuesta es el rango del barrido y no los datos.

El explorador (`src/tmm/landscape.py`) no sabe nada de óptica ni de transporte:
toma un invocable de coste, los ejes, y un invocable opcional que informa
magnitudes derivadas. `validate_landscape_loss.py` lo comprueba contra superficies
analíticas cuya degeneración se conoce, incluido un valle en cresta, que es la
forma que toman tanto el problema de σ frente a espesor como el de u frente a w.

Ejecutado sobre el ajuste a la reflectancia de un dispositivo real, reproduce de
forma independiente el barrido de sigma dedicado: σ de 20 a 25 nm y espesor del
absorbedor de 617 a 648 nm ajustan todos dentro del 5% del mejor coste.

### Calificación de calidad Kramers-Kronig

Cada material lleva un veredicto sobre si su `n` tabulada se sigue de su propia
`k`. Se muestra por capa en la tabla del apilamiento, en el diálogo de Fuentes y
en la hoja Sources del libro, como Consistent o Inconsistent.

El veredicto lee un número local: el mayor rms del residuo en
cualquier tramo de 0.3 eV del 80% central del intervalo de energía de fotón de la
ventana. El límite es 1.5%, el nivel que no supera el 95% de 47 de
las 49 columnas de modelo exactamente causales de Palm una vez quitado el fondo
descrito más abajo. Las otras dos contienen cada una una línea de Tauc-Lorentz de
0.0001 a 0.0003 eV de ancho, un artefacto del ajuste de la fuente que ninguna malla
de 1 nm resuelve, y se dejan fuera. El rms de toda la
ventana también se calcula y se muestra al lado. No se divide en bandas de calificación (de Excellent
por debajo del 1% a Bad por encima del 10%), porque los controles negativos mostraron
que las bandas no aportaban evidencia: los defectos introducidos en las columnas
exactas de Palm se detectaban con el mismo 5% que ya alcanzan las columnas sin
alterar. Con el fondo de dos polos y el límite de 1.5% el número local detecta
un abultamiento de 0.05 en `n` en nueve de cada diez columnas exactas y en dos de
cada tres de las bien medidas, y un desplazamiento de 0.08 eV de `k` respecto de `n`
en tres de cada cuatro de las bien medidas. Un desplazamiento
constante, una inclinación o un escalado de `n`, o una línea de base en `k`, pasa
sea cual sea su tamaño, porque esas son las formas que quita el fondo, así que
aprobar es una evidencia débil.

Un segundo control prueba si ese límite se traslada a absorbedores con un borde de banda y un
excitón, que los conductores transparentes en que se apoya no tienen: 9,600 espectros de perovskita sintéticos
exactamente causales (`tools/make_perovskite_control.py`) en cuatro ventanas, mallas de 1 a 10 nm y anchos de
excitón de 0.005 a 0.05 eV. Cuando el pico más estrecho de `k` abarca tres pasos de malla o más, el percentil 95
del número local es 1.11% y el 2.6% de los espectros supera el límite, de modo que el límite se mantiene. Cuando
un rasgo es más estrecho, la transformada no lo ve y los datos exactos fallan (percentil 95 de 2.94%, 22.3% sobre
el límite; 21% con anchos de 0.005 y 0.01 eV, 30% con una malla de 10 nm): el veredicto vale solo con esa
cantidad de pasos a lo ancho del pico más estrecho.
La hoja Sources registra el paso del archivo del que se importó cada columna ("Native step (nm)"), y para una
figura digitalizada el paso de la traza.

Solo se usa la dirección `k -> n`. Sobre la misma ventana es unos dos órdenes de
magnitud más exacta que `n -> k`, así que calificar con la otra dirección
calificaría sobre todo a la ventana.

El residuo se mide después de quitar un fondo de tres términos, `1`, `λ²` y
`1/λ²`. Esos son los términos dominantes del error de truncamiento que introduce
una ventana finita: el peso por encima de la ventana aporta una constante, y el
que está por debajo, que es absorción por portadores libres, aporta `1/ω²`. Quitar
solo la constante es la transformada anclada corriente y no basta. El silicio
cristalino tiene su punto crítico E2 en 288 nm, justo fuera del extremo azul de la
malla, y el conjunto de datos de referencia de Green puntúa un 13.8% contra un
fondo constante y un 4.8% contra los tres.

El fondo son los dos polos mismos y no sus términos dominantes: una
constante más `1/(E_uv² − E²)` y `1/(E_ir² − E²)`, con `E_uv` y `E_ir` ajustados en
una malla y mantenidos fuera de la ventana a un 5% de su intervalo de energía de
fotón. Un `E_uv` lejano y `E_ir = 0` devuelven los tres términos, así que no se
conserva nada de lo que quitaba el fondo anterior. Lo que cambia es un rasgo justo
fuera de la ventana, cuya curvatura los términos dominantes no podían seguir. En
las columnas exactas de Palm la mediana del residuo local baja de 3.0% a 0.9%. De
las dos tabulaciones de silicio cristalino que fallaban el límite de 4.7%, Jellison
1992 baja de 5.6% a 1.6%, justo por encima del límite de 1.5%, y Green 2008 a 3.5%,
cerca de su extremo azul, donde `k` vale 3.7 a 250 nm.

Hay dos clases de columna que se rechazan en vez de puntuarse, y los dos rechazos
importan.

Un metal no puede calificarse en absoluto desde una ventana del visible al
infrarrojo cercano. Su respuesta está dominada por portadores libres cuya fuerza
de oscilador se sitúa décadas dentro del infrarrojo, así que la `k` medida casi no
contiene nada de la integral que produce `n`. Calificada de todas formas, la plata
sale con un 2332% contra un fondo constante y un 534% contra los tres, lo que no
dice nada sobre la plata. El filtro es físico: `ε₁ = n² - k²` es negativa
dondequiera que la respuesta sea metálica, y un material negativo en más de la
mitad de su ventana se rechaza. Los cuatro metales del libro están en el 99.9% o
por encima; el siguiente material está en el 26%.

Una columna con `k = 0` se transforma en una constante, así que tras quitar el
fondo su residuo es exactamente cero y aprobaría a la perfección. No ha
aprobado, es no comprobada.

`MaterialDatabase.kk_quality` calcula y guarda en caché el veredicto bajo demanda,
así que un material registrado en tiempo de ejecución se califica igual que uno
que venía incluido. La columna del libro es una copia precalculada, refrescada por
`tools/refresh_kk_column.py`, para que la tabla de Fuentes pueda abrirse sin
ejecutar cien transformadas O(N²). Esto es independiente de la procedencia y
responde a otra pregunta: una columna puede ser exactamente los números publicados
de algún artículo y aun así fallar, y otra puede estar verificada hasta la
precisión de coma flotante contra un catálogo público y ser no calificable aquí.

### Elegir el espectro incidente

Toda fotocorriente se calcula contra el espectro elegido en la barra de
herramientas, al nivel indicado a su lado. AM1.5G a 1000 W/m² es el valor por
defecto y reproduce todas las versiones anteriores de esta herramienta.

Incluidos en `data/spectra.csv`: AM1.5G (ASTM G173-03 global tilt, 1000.371 W/m²),
AM0 (ASTM E-490, truncado en 4000 nm, 1354.35 de la constante solar de
1366.09 W/m²) y la V(λ) fotópica CIE 1924 de cvrl.org, que alcanza exactamente 1.0
en 555 nm.

El nivel puede fijarse como una irradiancia en W/m² o como una iluminancia en lux,
esta última mediante `lux = 683 ∫E(λ)V(λ)dλ`. La conversión depende de la forma
del espectro, así que los mismos lux son una potencia muy distinta para luces
distintas: AM1.5G a un sol son 109,454 lx, o 109.5 lm/W.

No se incluye ningún espectro de interior. Los iluminantes CIE de LED blanco LED-B1
a B5 están publicados en CIE 15 y no son libremente redistribuibles, y una
temperatura de color no determina un espectro: generar uno daría un cuerpo negro,
que no es lo que emite un LED con conversión por fósforo. El consenso de 2026 sobre
medición fotovoltaica de interior (doi:10.1038/s41560-026-02101-x) recomienda medir
la propia lámpara, adoptar LED-B3 o LED-B4 como referencia con LED-B1 para trabajo
residencial cálido, y ensayar a 50, 200 y 1000 lx. Cargue la distribución espectral
de potencia medida con "Cargar espectro..." y fije la iluminancia: el archivo lleva
la forma, los lux llevan el nivel. Escalar AM1.5G hacia abajo hasta unos lux de
interior no es un sustituto, y el tamaño del error es fácil de ver: 200 lx son unos
183 µW/cm² con la forma de AM1.5G, frente a los 62.6 a 65.5 µW/cm² (380 a 780 nm)
que el consenso da para los iluminantes LED.

#### Ensayar un apilamiento bajo luz de interior, paso a paso

La fotovoltaica de interior no es la fotovoltaica solar con menos brillo. El
espectro es distinto, no solo más tenue, y el error más común con diferencia es
tomar AM1.5G y bajarla. Este es el procedimiento, siguiendo el consenso de 2026
sobre medición fotovoltaica de interior (doi:10.1038/s41560-026-02101-x).

**1. Mida el espectro de su lámpara.** Este es el paso que no se puede saltar.
Ponga un espectrorradiómetro calibrado donde vaya a estar el dispositivo, orientado
hacia la luz como lo estará el dispositivo, y guarde el resultado en dos columnas:
longitud de onda en nm y luego irradiancia espectral. Una temperatura de color no
es un sustituto. La CCT no determina un espectro, y dos lámparas vendidas ambas
como 2700 K pueden diferir en varios por ciento en la fotocorriente que producen,
porque la mezcla de fósforos es cosa del fabricante.

**2. Cárguelo.** Barra de herramientas, `Claro` → `Cargar espectro...`. Se acepta
cualquier archivo de texto de dos columnas: tabulaciones, comas, punto y coma o
espacios, y las líneas de cabecera se saltan. Las unidades de la segunda columna no
importan, porque el paso 3 la reescala. De eso solo sobrevive la forma del
espectro, que es todo lo que se le pide al archivo.

**3. Fije el nivel en lux.** Cambie la caja de unidades de `W/m²` a `lux` e
introduzca la iluminancia. El consenso pide tres: **50 lx**, una habitación
tenue; **200 lx**, la condición principal de reporte y típica de un escritorio de
oficina; y **1,000 lx**, un espacio comercial luminoso como un supermercado.
Informe las tres. La conversión de lux a irradiancia pasa por la respuesta del ojo
V(λ), así que depende de la forma del espectro que haya cargado y no de ninguna
suposición hecha aquí.

**4. Estreche el rango de longitudes de onda a la lámpara.** En Ajustes del
apilamiento, fije el rango aproximadamente a la banda en la que la lámpara emite de
verdad, normalmente 380 a 780 nm, en vez de los 325 a 850 nm por defecto. No es
estrictamente necesario, ya que las longitudes de onda fuera del espectro cargado
no reciben luz y no aportan corriente, pero elimina la advertencia del paso 5 y
mantiene las figuras en la región donde hay algo que ver.

**5. Lea la pestaña Consistencia.** Informa de si el espectro cubre el rango
calculado:

    The spectrum covers the computed range
      led_2700K stops at 380-780 nm; 325-380 nm and 780-850 nm is outside it
      (24% of the points)

Para un LED blanco eso es esperable y no requiere acción: la lámpara no emite nada
ahí y la fotocorriente correctamente lo excluye. Importa cuando el archivo estaba
truncado en vez de terminado, porque entonces la banda que falta es luz que el
dispositivo vería de verdad. La pestaña dice qué caso es el que no puede
distinguir, y el paso 4 hace que la pregunta desaparezca.

**6. Si quiere una lámpara de referencia en vez de la suya.** El consenso nombra
**LED-B3 (4,000 K)** o **LED-B4 (5,000 K)** como la referencia de buenas prácticas,
con **LED-B1 (2,700 K)** para trabajo orientado a iluminación residencial cálida.
Esos cinco iluminantes CIE de LED blanco están publicados en CIE 15; consígalos y
cárguelos exactamente como en el paso 2. Deliberadamente no se incluyen aquí: no
son libremente redistribuibles, y generar uno a partir de su temperatura de color
produciría un cuerpo negro, que no es lo que emite un LED con conversión por
fósforo.

**Qué no hacer, con el número al lado.** No atenúe AM1.5G hasta una iluminancia de
interior. Es el atajo evidente y está equivocado por un factor de unos tres: la
forma de AM1.5G fijada a 200 lx da **183 µW/cm²**, mientras que el consenso da
**62.6 a 65.5 µW/cm²** (380 a 780 nm) para los iluminantes LED a esos mismos 200 lx
(35 a 37 µW/cm² en el consenso son densidades de potencia máxima,
no irradiancias). La luz solar pone
casi toda su potencia en el infrarrojo, donde el ojo la puntúa como nada, así que
igualar los lux desiguala mucho la potencia. La aplicación le dejará hacerlo, y la
J_SC,max resultante será demasiado grande.


**Un cruce a la región de portadores libres puede calificarse en vez de
rechazarse.** La regla de arriba, el rechazo, es la predeterminada y es con la
que se calcularon las calificaciones guardadas en el libro. La ventana de
Fuentes lleva un interruptor, "Calificar cruces a portadores libres", que la
cambia: con el interruptor activado, cada una de esas columnas se califica sobre
la parte de su ventana por debajo del cruce y el veredicto dice dónde se detuvo,
como "Inconsistent (1.66%, graded to 1260 nm)".

El argumento a favor del interruptor es la misma medición que justifica el
rechazo. Si el residuo se mueve en un factor de cuarenta mientras los datos no,
lo que está mal es la ventana y no los datos, y el remedio que se sigue es
detener la ventana en el cruce y calificar lo que queda. Lo que eso devuelve es
una cota superior y no una mejor estimación, porque la transformada ya está
siendo forzada a medida que la ventana se acerca al cruce: el mismo óxido de
indio y estaño tiene un rms de 1.76% hasta su cruce en 1260 nm y 0.3% sobre 325 a
1000 nm. El material es al menos así de autoconsistente.

Es un interruptor y no la opción por defecto porque la regla publicada es el
rechazo y una compilación de serie debe reproducir los números publicados.
La herramienta de encuesta acepta
`--grade-crossovers` por la misma razón.

### Suelo sub-gap: el segundo eje de calidad de los datos

La calificación Kramers-Kronig responde a si `n` y `k` concuerdan entre sí. Es casi
ciega a una línea de base que varíe lentamente sumada a `k`, porque tal línea de
base apenas perturba la dispersión de `n`. Un conjunto de datos puede por tanto ser
completamente autoconsistente y aun así afirmar que hay absorción cien nanómetros
por debajo de su propio borde: `CsPbI₃:Eu γ-phase [1.74] (Valastro 2021)` es
Consistent en Kramers-Kronig y su absorción nunca baja de 6.0e3 /cm en los 104 nm
de datos más allá de su borde.

La segunda medida es el rango dinámico en décadas, desde el pico de absorción hasta
el valor más bajo alcanzado en la cola pasado el borde. Clean por encima de 4.5
décadas, Slight hasta 3, Floor hasta 2, y Severe por debajo.

Tres reglas hacen que la profundidad sea la que los datos resuelven de
verdad. El borde es donde la absorción cae a 1e4 /cm, el umbral de E04, o a una
décima del pico si eso es menor; la décima sola, en un absorbedor
fuerte, quedaría muy por encima del gap (656 nm en una película de FA-Cs PbI3 cuyo E04
cae en 797 nm), de modo que datos que terminan antes del gap pasarían la regla de
los 100 nm. Una cola de menos de 100 nm se califica igualmente si ya ha caído tres
décadas por debajo del borde, lo que una cola medida por deflexión fototérmica hace
en 30 a 50 nm. Y una cola que termina en ceros exactos se califica en su último
valor distinto de cero: medirla hasta el suelo de 0.1 /cm calificaría
94 de 100 colas Clean del libro de la revisión sobre ceros que no resuelven nada, de
una curva digitalizada por debajo de un píxel, de un ajuste recortado o de un modelo
sin nada por debajo de su gap.

Dos filtros lo mantienen honesto, los dos físicos y los dos calibrados contra el
libro. Un material cuyo pico esté por debajo de 1e4 /cm no tiene borde de absorción
desde el que caer y se rechaza: el vidrio sodocálcico tiene su pico en 0.8 /cm y
una versión anterior lo calificaba como Severe. También se rechaza un material cuya
absorción suba más de 2 veces desde su mínimo hacia el extremo rojo de sus datos,
porque eso es absorción por portadores libres y no un suelo; el IZO sube por un
factor de 18. Una capa transportadora con una meseta genuina *no* se rechaza,
porque una absorción parásita que en realidad no está es exactamente igual de
engañosa que una absorción sub-gap que en realidad no está.

`MaterialDatabase.sub_gap_quality` lo calcula y lo guarda en caché; `data_quality`
devuelve el peor de los dos veredictos, que es lo que muestra la columna `Datos` de
la tabla del apilamiento, de modo que una celda nunca puede informar un aprobado
que otra comprobación contradiga. La pestaña Consistencia va más allá y pone precio
al hallazgo en fotocorriente: con un absorbedor con suelo informa cuánta de la
J_SC,max de la capa viene de más allá de su propio borde hacia el rojo, que para
Ball entre 325 y 1000 nm son 7.65 de 28.98 mA/cm².

### Bandas de k = 0 rellenadas

Una racha de ceros exactos en `k` con absorción a ambos lados no es una medición
de transparencia: es lo que la fuente no pudo resolver. `tools/fill_zero_bands.py`
rellenó todas las de la biblioteca, dieciocho columnas, cada una con el método
que corresponde a cómo surgieron sus ceros, y la nota de cada columna dice qué se
hizo. Un trazo cuyo `k` quedó por debajo de la resolución de la figura se
puentea, continuando cada flanco con su propia pendiente logarítmica, por debajo
de la resolución y por encima del suelo de 0,1 cm⁻¹. Un trazo que es ruido de
píxel junto a su eje se sustituye por un ajuste suave. Una región sub-gap
tabulada que es el ruido del propio ajuste se sustituye por el borde continuado
con su pendiente de Urbach hasta el suelo. Los huecos de uno a tres puntos se
interpolan en ln `k`.

Cada tramo escrito por una herramienta figura en la hoja **Modelled k** del libro,
junto con dos colas continuadas antes a mano. La calificación sub-gap lee una
columna solo hasta su primer tramo modelado: una cola rellenada se usa en el
cálculo, pero nunca se califica como si fuera medida.

### Apariencia

Una paleta clara, una oscura y una para daltónicos, elegidas desde la barra de
herramientas de la aplicación y recordadas entre sesiones. La barra de herramientas
lleva lo que se aplica a toda la sesión: el proyecto, el libro de materiales, las
fuentes y el tema. El espectro incidente también estaba ahí antes y ya no, porque
se aplica a un cálculo y no a una sesión; está en la pestaña Apilamiento
individual, en la caja Funcionamiento de la celda solar, justo encima de las
corrientes que decide. Cambiar de tema repinta la interfaz y recolorea las figuras
que ya están en pantalla, ya que los rcParams de matplotlib solo afectan a las
figuras creadas después.
**Hay dos tamaños de texto**, Normal y Grande, junto al tema. Normal es el tamaño
con el que se midió cada anchura de esta ventana; Grande es de 13 puntos, para un
proyector o una pantalla grande. No es un zoom: las columnas de las tablas, las
cajas de ajustes y los puntos de información se vuelven a medir con la nueva
fuente, y las figuras toman de ella las etiquetas de sus ejes, así que no se
recorta nada ni queda nada atrás en el tamaño antiguo. Cambiar de tema o de
idioma no lo deshace.
**Tres idiomas de interfaz**, inglés, español y chino mandarín, desde la misma
barra de herramientas. Los menús, las etiquetas, las descripciones emergentes y
las figuras de este manual siguen la elección, y este manual también: está
traducido por completo. Un documento que no lo esté, el registro de cambios
entre ellos, recurre al inglés y lo dice bajo el cuadro de búsqueda. Los nombres
de material no se traducen nunca, porque son claves de la base de datos que el
código vuelve a leer y no etiquetas.

Cada entrada lleva un icono: un sol, una luna creciente, y un disco partido por el
relleno para el tema de daltónicos, que es la misma afirmación que ese tema hace
sobre las curvas. Se pintan con `QPainter` en vez de escribirse como caracteres. Un
carácter para un sol cae en la fuente de emoji que la máquina tenga por casualidad,
al tamaño que esa fuente crea correcto, en color, al lado de un texto que no lo
está. Pintados, igualan el peso de la etiqueta y toman el color de primer plano de
la propia paleta, así que el icono es oscuro en un tema claro y claro en uno
oscuro, y se redibujan cada vez que cambia el tema.

El tema para daltónicos merece describirse con precisión, porque la descripción
obvia sería falsa. Los colores de las gráficas ya son los cinco tonos seguros para
daltónicos de IBM en *todos* los temas, y los veredictos de consistencia ya son
azul, ámbar y magenta en vez de verde y rojo. Lo que queda faltando es que dos
curvas se separen solo por el tono. Este tema añade un segundo canal: cada curva
lleva un patrón de trazos y un marcador además de un color, fijos por magnitud, así
que la reflectancia es continua, la transmitancia de trazo largo, la absortancia de
trazo y punto y un residuo punteado en todas las pestañas, y se ciclan cinco
patrones distintos para las series que no tienen un significado fijo. Sobrevive a
una impresión en blanco y negro, cosa que ninguna elección de paleta hace. El orden
de colores cambia también del orden por tono al orden por luminancia, ya que el
orden publicado pone el púrpura junto al magenta y esos dos difieren en 0.002 de
luminancia relativa; lo mejor que puede hacer un conjunto de cinco colores es una
separación mínima entre vecinos de 0.11, que es una mejora y no una solución, y la
razón de que los trazos lleven el peso real.

`series_style(i)` y `role_line(role)` devuelven los argumentos con nombre para una
llamada de dibujo, así que un punto de llamada se escribe una vez y se comporta
correctamente en los tres temas. Cada uno etiqueta su línea con un `gid`, que es lo
que permite a `restyle_figures` entrar en una figura ya dibujada y cambiar sus
patrones. Solo se tocan las líneas etiquetadas: unos ejes contienen también reglas
de umbral, superposiciones de ajuste y series de puntos medidos cuyos trazos
significan algo concreto, y reescribirlos convertiría un umbral punteado a
propósito en una curva.

Las tres paletas viven en `src/gui/theme.py` como diccionarios con claves
idénticas, así que añadir una cuarta es cuestión de añadir un diccionario. Cada
subcontrol de cada widget tiene estilo explícito, no solo los widgets: en cuanto
una hoja de estilo toca un QComboBox o un QSpinBox, Qt deja de dibujar sus flechas
e indicadores de forma nativa y cae en primitivas negras peladas, que es lo que
deja marcas oscuras sueltas en una interfaz por lo demás clara.

El estilo de las figuras se aplica al importar `plot_canvas` y no desde `main()`,
así que un lienzo construido por un script o una prueba coincide con uno construido
por la aplicación, y los marcadores de datos toman su color de la paleta en vez de
fijar el negro en el código.

La paleta de Qt se fija desde el mismo diccionario que la hoja de estilo. Eso
parece redundante, ya que la hoja de estilo pinta todo lo que el usuario ve, y no
lo es: cualquier cosa que le pregunte a Qt de qué color es la interfaz recibe la
paleta. En un escritorio en modo oscuro Qt reparte una paleta oscura mientras esta
aplicación se pinta clara, y la barra de navegación de matplotlib hace exactamente
esa pregunta para decidir si invierte sus iconos. El resultado era una barra
dibujada en blanco sobre blanco, vacía salvo por sus dos flechas deshabilitadas.

**Pantallas estrechas.** Ninguna pestaña necesita desplazamiento lateral hasta una ventana de 1024 px de ancho (1280 px es una pantalla de 1920 px al 150 %). Las filas de botones y campos pasan a una segunda línea, los bloques de dos columnas se apilan y, en la pestaña de la pila óptica, los gráficos pasan debajo de la tabla cuando a su lado quedan menos de 380 px. Un divisor que usted arrastra conserva su posición. La ventana Fuentes conserva los materiales marcados en una búsqueda anterior, "Materiales de la pila" empieza desmarcado y su gráfico de n,k muestra λ y n o k de cada curva bajo el puntero.

**Búsqueda.** La ventana de fuentes tiene dos cuadros de búsqueda uno al lado del otro: Buscar material y Buscar autor. Buscar material muestra primero el material mismo, luego los nombres que empiezan por lo escrito, y busca dentro de los nombres solo si ninguno empieza así, como siempre hicieron los desplegables de la pila: ITO muestra los conjuntos de ITO y ya no MAPbI3 on glass/ITO ni las películas [on ITO]. Buscar autor lee solo el autor y el año del nombre, por ejemplo Palm u Holman 2013; una de sus palabras debe empezar por lo escrito (Li encuentra Li, Liu y Lin) y no hace falta escribir los acentos. Los dos cuadros se aplican juntos. El filtro de Probar otros materiales usa la misma regla. La ventana ya no se abre con un recuento de materiales verificados.

La barra de herramientas nombra la base de datos en uso. Muestra solo el número de materiales ("685 materiales", con "(archivo externo)" para un libro puesto junto al programa); el nombre del archivo, su fecha y su ruta están en la descripción emergente. En la ventana Fuentes, Copiar referencias y Copiar como BibTeX toman solo los materiales marcados.

### Leer la interfaz

**Las explicaciones están detrás de una i dentro de un círculo.** Cada una es una
frase que vale la pena leer una vez y que estorba a partir de entonces, y como
párrafos permanentes empujaban los controles y los resultados fuera de la pantalla.
Al pasar el cursor se muestra el texto; al hacer clic también, para un panel táctil
donde mantener el cursor el tiempo suficiente resulta incómodo.

**La página es gris y los cuadros sobre ella son blancos**, de modo
que un grupo de controles se lee como una tarjeta con su título encima. La pestaña
seleccionada lleva una barra del color de acento bajo su nombre, y las páginas
dentro de una pestaña (la definición del apilamiento y el ajuste de R / T, las
páginas de Ayuda) se eligen con botones redondeados. Las acciones de la barra de
herramientas llevan iconos; las cuatro de sesión (nueva, abrir, recientes y
guardar) muestran solo el icono, y la ayuda emergente da el nombre y el atajo. La
etiqueta de la base de datos en la barra se acorta con puntos suspensivos cuando
la ventana es estrecha; su ayuda emergente tiene el texto completo.

**El botón que hace el trabajo es naranja**, el único color que no usa nada más.
No el verde convencional: el verde y el rojo son la pareja que desaparece bajo
las formas comunes de daltonismo, que es lo que toda la paleta está elegida para
evitar. El azul ya es el acento interactivo y el veredicto correcto, el dorado es
la advertencia, el magenta es el fallo, así que queda el naranja y se lee como
una acción y no como un estado. Los cinco son naranjas, en todas las pestañas:
Calcular R/T/A, Ejecutar análisis, Calcular fC(x), Extraer n y k y Ejecutar todas
las comprobaciones.

**La lista de materiales está ordenada, y al teclear se busca el material.**
Dentro de cada estante los materiales van alfabéticos por el material en sí, así
que los once conjuntos de ITO quedan juntos en vez de dispersos por el apellido
que sigue a ITO, y dentro de un mismo material van primero los mejores datos,
calificados por la peor de las dos comprobaciones de calidad, con las columnas
sin calificar al final. Al teclear en un desplegable abierto se compara con el
nombre del material sin su fuente ni el calificador entre corchetes y con los
subíndices aplanados, así que "Ag" llega a la plata y "MAPbI3" llega a "MAPbI₃".
El autor solo se busca cuando el material no da nada, que es lo que mantiene que
"Song" llegue a las nueve perovskitas de Song 2021 y evita que "Ag" caiga en ZnO
(Aguilar 2019). El diálogo de Fuentes tiene la misma búsqueda como un campo
propio, y teclear en cualquier parte de esa tabla va a él y no a la columna donde
estuviera el cursor.

**Las perovskitas laminares tienen su propio estante.** Las
perovskitas de haluro de plomo bidimensionales y cuasi-2D están en Quasi-2D
perovskites, y sus nombres llevan el número de capas, la cantidad de octaedros
PbI₆ en cada lámina inorgánica, como "[n=2]". El encabezado del estante lo dice,
porque en el resto de la aplicación n es el índice de refracción. Song 2021 da el
n de cada una de sus películas. Jung 2021 no lo da, así que sus nombres llevan el
n nominal de la fórmula, y la nota de cada una lo contrasta con el pico excitónico
de la propia película.

**Un panel vacío dice qué está esperando.** Una figura a la que no se le ha dado
nada que dibujar lleva una línea de texto gris en vez de un marco reglado de 0.0
a 1.0, y lo mismo una tabla de resultados antes de que se pulse su botón. Unos
ejes rotulados con los valores por defecto de matplotlib no son una afirmación
sobre esta aplicación, y un lector no debería tener que deducir si un panel está
vacío porque no hay datos o porque los datos son todos cero.

**La rueda siempre desplaza la página.** Las listas desplegables, los selectores
numéricos y los lienzos de gráfica consumen por defecto un evento de rueda, lo que
en un formulario alto significa que la página se para en seco en el primer control
y lo edita en silencio. Ahora entregan el evento a la página, sin excepción para un
control que ya tenga el foco: esa excepción era lo que permitía que un límite de
ajuste en el que el usuario había hecho clic antes se tragara el desplazamiento.
Los valores se escriben, se arrastran en las flechas, o se recorren con las teclas.

Las tablas eran el tercer caso y el que más costó encontrar, porque el rango de
desplazamiento era correcto todo el tiempo y lo que no lo era era la entrega. Un
`QTableWidget` es él mismo un área de desplazamiento: acepta un evento de rueda
tenga o no adónde desplazarse y no pasa adelante uno que no use, así que cada
pestaña alta se detenía donde estuviera su tabla y las gráficas de más abajo
quedaban inalcanzables. Estas no se tragan como los controles de arriba, ya que una
tabla con más filas de las que puede mostrar debe seguir desplazándose. Se queda
con la rueda mientras tenga adónde ir en la dirección pedida, y se la entrega a la
página en cuanto no lo tiene.

**Las gráficas se amplían desde su barra de herramientas.** La
lupa dibuja un rectángulo para ampliar, las flechas cruzadas desplazan, la casita
vuelve a la vista completa, y el disco guarda la figura a resolución de
publicación. El zoom con rueda atraparía el desplazamiento justo donde el usuario
intenta pasar de una figura.

**Un error de Python se muestra en vez de matar la aplicación.** PyQt no deja que
una excepción salga de una ranura: llama a `qFatal`, y el proceso desaparece sin
ventana, sin mensaje y sin línea de registro, así que un error de programación
corriente se presenta como "el programa se cerró de repente". Dos versiones
distribuidas no podían abrir el diálogo de banda prohibida exactamente por eso.
Ahora un gancho de excepciones suprime el aborto, nombra el error en un diálogo,
escribe la traza en `error_log.txt` junto al ejecutable, y deja la ventana
funcionando. Si alguna vez ve ese diálogo, ese archivo es lo que hay que enviar.

**La tabla de resultados se comprime para caber en vez de desplazarse.** Dieciocho
columnas a su anchura natural se van bastante más allá de cualquier ventana, y una
tabla desplazada de lado no se puede leer a lo ancho, que es para lo que están
estas columnas: fC(0) frente a una abscisa junto a fC(0) frente a la otra. Las
cabeceras llevan una forma corta con el nombre completo y la unidad en una
descripción emergente, y una pasada de ajuste quita el sobrante de las columnas más
anchas. El CSV exportado conserva los nombres completos, ya que eso es lo que
encabeza un archivo guardado.

**El manual va en serifa, justificado, en una columna medida.** La interfaz va
en palo seco porque una interfaz se lee de un vistazo; esta pestaña es el único
sitio de la aplicación donde alguien lee de corrido, y para eso una serifa es más
fácil, que es la razón por la que casi todos los libros van en una. La columna se
mantiene en unos tres alfabetos y medio en minúscula, cerca de noventa
caracteres, porque el ojo pierde el sitio al volver del final de una línea mucho
más larga: en una ventana maximizada el texto llegaba a ciento ochenta caracteres
por línea. Los títulos siguen alineados a la izquierda, y también todo lo
preformateado y todo lo que va dentro de una tabla, donde justificar solo abriría
ríos.

**Los números se escriben con tres decimales**, en la notación que los lleve.
Tomada al pie de la letra la regla destruye la mitad de las magnitudes de aquí:
fc'(0) ronda -7e-5 y un formato fijo de tres decimales lo representa como "-0.000",
que no es un valor redondeado sino uno equivocado. Así que decimal simple donde la
magnitud lo permita, científica donde no, y los enteros dejados como enteros,
porque "600.000 nm" reclama una precisión que el espesor no tiene.

### Registro de cambios

La pestaña Registro de cambios renderiza `CHANGELOG.md`, que lista cada versión con
su fecha y marca las entradas que cambiaron números que versiones anteriores ya
habían informado. Léalas antes de comparar resultados viejos con nuevos. Igual que
con la documentación, una copia externa junto al ejecutable tiene precedencia sobre
la incluida.

Esa precedencia es lo que permite distribuir una corrección sin recompilar, y es
también una forma de leer un documento caducado sin darse cuenta. Dos cosas lo
impiden. La compilación reescribe las dos copias externas después de enlazar, así
que nunca son más antiguas que el ejecutable. Y `--selftest` informa qué copia de
cada documento se resuelve y falla si una externa difiere de la incluida siendo más
antigua que la compilación, ya que eso solo puede ser un resto. Una copia externa
más nueva se sigue respetando, porque eso es el propósito de la función.

Si la pestaña de Ayuda o la de Registro de cambios alguna vez parece desactualizada,
borre `DOCUMENTATION.md` y `CHANGELOG.md` de al lado del ejecutable: las copias
incluidas toman entonces el relevo y tienen garantizado coincidir con la
compilación.

### Alineación de la banda prohibida

Aquí aparecen dos bandas prohibidas distintas:

```
Eg,PV     energía del fotón en el pico de dEQE/dE       una propiedad del dispositivo
Eg,Tauc   ordenada en x de la parte lineal de (αE)^p    una propiedad del archivo n,k
          frente a E, con p = 2 directa, p = 1/2 indirecta
```

Cuando discrepan, el TMM está calculando el borde de absorción de un material con
la banda prohibida equivocada, y Tf, el perfil de generación y todo lo que viene
después heredan ese error. La pestaña informa las dos y el desajuste en meV.

"Actualizar n,k del absorbedor para que coincida con la banda prohibida" resuelve
el desplazamiento rígido en longitud de onda Δλ que lleva Eg,Tauc sobre Eg,PV,
registra el par desplazado como un material nuevo, apunta la capa activa a él, y
recalcula. El desplazamiento se resuelve numéricamente en vez de tomarse de
diferencias hc/Eg, porque desplazar λ también reescala α = 4πk/λ y repesa el eje
(αE)^p, así que una estimación analítica solo a partir de hc/Eg cae a una fracción
de nanómetro de distancia.

El desplazamiento compara magnitudes iguales. La Eg,PV de la
medición se compara con la misma magnitud calculada a partir de la absortancia
modelada del absorbedor, el pico de su derivada respecto de la energía del fotón,
y el objetivo de Tauc se desplaza en esa diferencia. Comparar directamente la
Eg,Tauc del archivo con la Eg,PV del dispositivo mezcla dos definiciones de la banda
prohibida: en el ejemplo incluido difieren en 9 nm, aunque las constantes del
ejemplo describen su propio dispositivo.

Basta con pulsar una vez. El desplazamiento se resuelve sobre el propio borde
modelado: la óptica se recalcula con los n,k desplazados sobre los espesores del último análisis hasta
que la Eg,PV de la absortancia modelada coincide con el objetivo. Antes, la distancia entre las dos
Eg,PV se trasladaba a la banda de Tauc como si un desplazamiento rígido moviera el borde modelado
nanómetro a nanómetro; en una película de 480 nm lo mueve menos (7.7 nm de desplazamiento movieron el
borde 2.7 nm en el ejemplo incluido), de modo que cada pulsación dejaba un residuo. El ajuste de la
reflectancia también compensa el espesor del absorbedor con su n: un desplazamiento de 1 nm mueve el
espesor ajustado unos 2 nm, y eso vuelve a mover el borde. Con "Reajustar los espesores y repetir hasta
que los bordes coincidan" (activado por defecto) la pestaña reajusta y vuelve a alinear, hasta 5
rondas, hasta que las dos Eg,PV coinciden dentro de 0.5 meV, y la línea de estado dice cuántas rondas
hicieron falta. En el ejemplo incluido, con los n,k del absorbedor desplazados 5 u 8 nm, dos rondas
reducen un desajuste de 10 a 17 meV a menos de 0.5 meV. Si la línea de estado dice NOT aligned, revise
primero el ajuste del espesor: unos n,k muy desplazados (20 nm) pueden llevarlo a otro orden de franja.

Dos cosas que conviene tener presentes:

- **Eg,Tauc es la ordenada en x de la recta ajustada**, −b/m, nunca el punto donde
  los propios datos dejan el eje.
- **La ventana de Tauc se encuentra con una búsqueda.** Se ajusta toda ventana de al menos
  5 puntos que *empiece* dentro de 0.05 eV del inicio de la absorción, y entre
  aquellas cuyo R² cae dentro de 0.001 del mejor, gana la más larga. El inicio es
  donde α alcanza 1e4 cm⁻¹, el umbral E04, que es un nivel absoluto y no una
  fracción del pico del propio conjunto de datos, porque un conjunto con un suelo
  sub-gap nunca baja lo suficiente como para que una fracción signifique algo.

  Cada una de esas tres elecciones sostiene el resultado. R² en vez de la
  dispersión residual, porque (αE)² cruza cuatro o cinco décadas sobre un borde y
  un criterio de dispersión no es libre de escala, así que prefiere un trozo plano
  de cola sub-gap; un criterio de dispersión ajustará tan contento un trozo plano
  de cola sub-gap con un R² perfecto y devolverá una banda prohibida que es la
  mitad de la real. La ventana más larga dentro de una tolerancia en vez del mejor
  R² sin más, porque en una curva muestreada cada 0.002 eV cinco puntos
  consecutivos cualesquiera puntúan 1.0000 y la respuesta la decidirían cuáles
  cinco caen en el inicio. Y una ventana que debe empezar cerca del inicio, porque
  la curva de Tauc de un absorbedor real es más recta bastante por encima de su
  banda prohibida que en su propio borde de banda, así que una búsqueda libre de
  empezar más arriba se va caminando hacia el UV.

- **Sin borde no hay banda prohibida.** Un material sin borde de absorción dentro
  de sus datos no recibe banda prohibida de Tauc, solo el motivo: α sigue en el
  inicio o por encima de él en la longitud de onda medida más larga, o nunca lo
  alcanza. El ajuste lee solo las longitudes de onda en las que se midió el
  conjunto de datos, nunca los valores de borde que se mantienen más allá. Para
  ajustar esos datos a propósito, mueve el inicio en el diálogo: bájalo para un
  absorbedor débil, o súbelo por encima de un suelo sub-gap.
- **Un ajuste sospechoso lo dice.** El resultado lleva una advertencia cuando
  ningún punto con k > 0 queda por debajo del inicio, cuando la recta es pobre,
  cuando Eg queda más de 0.30 eV por debajo de la ventana desde la que se
  extrapoló, o cuando discrepa en más de 0.15 eV de la banda E04 de los mismos
  datos. Lo muestran tanto el diálogo como la lectura de la banda prohibida en la
  pestaña de IQE.
- **Desplazar es una suposición**, a saber, que el absorbedor es el mismo material
  con la banda prohibida desplazada. Razonable para un retoque de composición,
  falsa para un absorbedor genuinamente distinto. Nada se aplica sin confirmación,
  y los espesores registrados se ajustaron contra las constantes viejas, así que
  reajuste después de aplicar.

![Una gráfica de Tauc de un absorbedor incluido. El tramo resaltado es la ventana que eligió la búsqueda, y la línea de trazos es el ajuste cuya ordenada en x es la banda prohibida.](figure:tauc)

---

### Absorción parásita en las gráficas

El control sobre las figuras, **Sombrear en rojo donde A_par/A_act >**, sombrea
en rojo las longitudes de onda donde A_par/A_act supera un límite. A_par es la
absortancia modelada de todas las capas fuera del absorbedor y A_act la del
absorbedor. El valor por defecto es el 10%.

La banda se dibuja en los dos paneles de absorción fuerte, frente a α⁻¹ y ⟨x⟩. En
el rango de absorción débil y de Urbach el absorbedor toma poca luz, así que el
cociente supera allí cualquier límite útil, y el ajuste débil modela A_par por sí
mismo.

El mismo límite acota la ventana de absorción fuerte: los puntos dentro de la
banda quedan fuera del ajuste automático frente a α⁻¹ y ⟨x⟩ (vea "La ventana de
absorción fuerte" arriba). Allí la IQE es una EQE medida dividida por una
absortancia que el modelo óptico tuvo que repartir, así que lleva el error del
modelo. La banda se redibuja en cuanto cambia el límite; el ajuste lo sigue en el
siguiente Ejecutar análisis. El límite se guarda con el proyecto.

---

## 4. Modelo de colección fC(x)

Las expresiones analíticas de eficiencia de colección, como calculadora y como
ajuste.

![Eficiencia de colección frente a profundidad para cuatro longitudes de difusión, del modelo de difusión. Una L corta aparta la curva de la unidad cerca del contacto posterior.](figure:fc)
Funciona sin ninguna medición cargada, lo que lo hace utilizable para explorar los
modelos antes de que existan datos. Calcular dibuja entonces también la IQE que
implica el modelo, a través del perfil de generación del propio apilamiento,
porque para eso basta la óptica. La línea de estado indica que el perfil viene
del apilamiento, y Copiar añade esa IQE frente a la longitud de onda.

"Ajustar contra" ofrece un tercer nivel, **Pila frontal**, IQE = EQE / [(1 - R - T) Tf], el nivel
por defecto de la pestaña IQE: Tf quita las pérdidas de las capas frontales en una pasada y deja las de las capas
detrás del absorbedor. La tabla de parámetros es tan alta como sus filas, de modo que el modelo ambipolar de cuatro
interfaces no necesita barra de desplazamiento. Los intervalos (mín. y máx.) de las longitudes y los coeficientes de
difusión siguen al absorbedor de la pila: perovskita, Si cristalino, Si de película delgada, calcogenuro, III-V u
orgánico; se vuelven a fijar cuando cambia la clase y no se tocan en otro caso. Son intervalos de partida, no valores
de la literatura, y un ajuste que se detiene en uno de ellos debe ampliarse. Bajo los gráficos, "Eje de fC(x)" fija
el intervalo vertical del panel fC(x): 0 a 1, solo la curva (para que una forma de U poco profunda llene el panel)
o a mano.

Un proyecto guardado conserva el nivel de "Ajustar contra"; un proyecto guardado antes de que se guardara el nivel se abre con el nivel ya seleccionado.

### Definición

fC(x) es la probabilidad de que un par electrón-hueco generado a la profundidad x
contribuya a la corriente de los terminales. No se supone que los contactos
extraigan perfectamente: una velocidad de extracción finita S_ext entra como la
condición de contorno J = q·S_ext·Δn en el contacto, y S_ext → ∞ recupera el
resultado clásico de colección perfecta.

### Las ecuaciones

Numeradas como en el artículo, para que los números que muestra el selector de
modelo puedan consultarse aquí. Todo lo que sigue es lo que evalúa el código.

**Símbolos.** x es la profundidad dentro del absorbedor, 0 en la cara iluminada y
d en la parte de atrás. L es la longitud de difusión de los portadores
minoritarios y D su coeficiente de difusión; L_a y D_a son el par ambipolar. S_ext
es una velocidad de extracción en un contacto colector y S una velocidad de
recombinación en el opuesto; el caso general distingue las cuatro como S_{ext,f},
S_{ext,b}, S_f y S_b. ℰ es el campo a lo largo del absorbedor, V_t = kT/q, y
ℓ_f = 2·V_t/ℰ.

Cada f_C(x) de abajo se escribe como cociente de un numerador N y un denominador
D, para que ninguna expresión haya que leerla a lo largo de dos líneas.

**ec 15. Portador minoritario, solo difusión.** Un contacto extractor en x = 0 y
uno recombinante en x = d.

```fixed
N = cosh((d−x)/L) + (L·S/D)·sinh((d−x)/L)
D = (1 + S/S_ext)·cosh(d/L) + (D/(S_ext·L) + L·S/D)·sinh(d/L)

f_C(x) = N / D
```

S_ext → ∞ recupera el resultado de colección perfecta de los libros de texto.

**ec 17, con la ec 18. Portador minoritario, campo uniforme.** El campo apunta de
modo que empuja a los portadores colectados hacia x = 0.

```fixed
g = 1/ℓ_f + S/D

N = cosh((d−x)/L*) + L*·g·sinh((d−x)/L*)
D = cosh(d/L*) + (L*/(S_ext+S))·(g·S_ext − S/ℓ_f + D/L²)·sinh(d/L*)

f_C(x) = [S_ext/(S_ext+S)] · exp(x/ℓ_f) · N / D
```

**ec 18. La longitud acortada por el campo.**

```fixed
L* = L / sqrt(1 + (L/ℓ_f)²)        ℓ_f = 2V_t/ℰ
```

L* se reduce a L cuando ℰ → 0, que es la razón de que la ec 17 recaiga allí en la
ec 15.

**ec 19. Límite de campo fuerte en el contacto**, válido para d/ℓ_f ≫ 1.

```fixed
f_C(0) ≈ 1 − D·V_t/(L²·S_ext·ℰ)
```

Esto se invierte directamente para S_ext a partir de una f_C(0) medida, sin ningún
ajuste, que es el camino a usar con una serie en polarización, ya que ℰ cambia con
la polarización.

**ec 20. Ambipolar, sin recombinación en las interfaces.** Ambas interfaces
limpias, S_{ext,f} = S_{ext,b}.

```fixed
u = d/L_a        w = D_a/(L_a·S_{ext,eff})

N = cosh((d−x)/L_a) + cosh(x/L_a)
D = 1 + cosh(u) + (2w + u/2)·sinh(u)

f_C(x) = N / D
```

Simétrica bajo x → d − x, como debe ser. Depende solo de los dos grupos
adimensionales u y w, así que es un modelo de dos parámetros sean cuales sean los
valores absolutos de d, L_a, D_a y S_ext.

**ec 21. La velocidad de extracción efectiva**, cuando los dos contactos difieren.

```fixed
S_{ext,eff} = 2·S_{ext,f}·S_{ext,b} / (S_{ext,f} + S_{ext,b})
```

**ec 25. Ambipolar, solo recombinación posterior.** S_f = 0 y
S_{ext,f} = S_{ext,b} = S_ext.

```fixed
N = cosh((d−x)/L_a) + 2(L_a·S_b/D_a)·sinh((d−x)/L_a) + cosh(x/L_a)
D = 1 + (d·S_b/D_a + 1 + 2S_b/S_ext)·cosh(u)
      + (2D_a/(L_a·S_ext) + L_a·S_b/D_a + u/2)·sinh(u)

f_C(x) = N / D
```

**ec 23, con la ec 24. El resultado ambipolar general.** Cuatro velocidades de
interfaz independientes, sin suponer simetría.

```fixed
N = D_a·σ₁·cosh((d−x)/L_a) + 2L_a·σ₃·sinh((d−x)/L_a)
      + D_a·σ₂·cosh(x/L_a) + 2L_a·σ₄·sinh(x/L_a)

D = D_a·σ₁₀ + (d·σ₇ + D_a·σ₉)·cosh(u)
      + (2d·L_a·σ₅/D_a + D_a²·σ₆/L_a + L_a·σ₇ + d·D_a·σ₈/(2L_a))·sinh(u)

f_C(x) = N / D
```

**ec 24. Las diez combinaciones de interfaz.**

| | |
|---|---|
| σ₁ = (S_{ext,b} + S_b)(S_{ext,f} − S_f) | σ₆ = S_{ext,b} + S_{ext,f} + S_b + S_f |
| σ₂ = (S_{ext,b} − S_b)(S_{ext,f} + S_f) | σ₇ = S_{ext,b}·S_b(S_{ext,f} + S_f) + S_{ext,f}·S_f(S_{ext,b} + S_b) |
| σ₃ = S_{ext,b}·S_b(S_{ext,f} − S_f) | σ₈ = (S_{ext,b} + S_b)(S_{ext,f} + S_f) |
| σ₄ = S_{ext,f}·S_f(S_{ext,b} − S_b) | σ₉ = σ₈ + 2S_{ext,b}·S_b + 2S_{ext,f}·S_f |
| σ₅ = S_{ext,b}·S_{ext,f}·S_b·S_f | σ₁₀ = (S_{ext,b} − S_b)(S_{ext,f} − S_f) |

**Cómo encajan unas en otras.** La ec 23 se reduce exactamente a la ec 20 cuando
S_f = S_b = 0 y S_{ext,f} = S_{ext,b}.

**La ec 25 no es un caso particular exacto de la ec 23**, y la diferencia conviene
conocerla antes de elegir entre ellas. Reducir la ec 23 bajo las mismas
suposiciones da un numerador que lleva los coeficientes (1 + S_b/S_ext),
2·L_a·S_b/D_a y (1 − S_b/S_ext), mientras que la ec 25 tal como está publicada
lleva 1, 2·L_a·S_b/D_a y 1. Las dos coinciden a primer orden en S_b/S_ext y se
separan a medida que esa razón crece. Prefiera la forma general salvo que se sepa
que S_b está muy por debajo de S_ext.

### Modelos

**Formas canónicas.** La pestaña se abre con fC(x) escrita con los valores
que la pestaña IQE mide en el frente, sin velocidades de interfaz:

| Transporte | Con fC(0) y fC'(0) | Con fC(0) y ⟨fC⟩ |
|---|---|---|
| Difusión ambipolar (La) | fC(0) cosh(x/La) + fC'(0) La sinh(x/La) | fC(0) K0(x) + ⟨fC⟩ K1(x) |
| Difusión de minoritarios (L) | la misma con L | la misma con L |
| Deriva-difusión de minoritarios (L, E) | [(d fC'(0) + b fC(0)) exp(a x/d) + (a fC(0) - d fC'(0)) exp(-b x/d)] / (a + b) | fC(0) K0(x) + ⟨fC⟩ K1(x) |

con a·b = d²/L², a - b = E·d/Vt, Φ(z) = (exp(z) - 1)/z,
K0 = [Φ(a) exp(-b x/d) - Φ(-b) exp(a x/d)] / [Φ(a) - Φ(-b)] y
K1 = [exp(a x/d) - exp(-b x/d)] / [Φ(a) - Φ(-b)]; sin campo a = b = d/L.
Ninguna forma usa fC(d) ni fC'(d). Los valores llegan solos desde la pestaña IQE y
la longitud de difusión queda marcada para ajustar. Cada valor tiene un Min y Max
de ±3σ de su error en la pestaña IQE: se mantiene fijo salvo que se marque su
casilla Fit, y marcado se mueve solo dentro de ese intervalo. Un valor cuyo error
no es menor que un tercio del valor no recibe intervalo, y la línea de estado lo
dice. En las formas sin campo, fC(0), fC'(0) y ⟨fC⟩ dan la longitud sin ajuste, y
la línea de estado la informa. Con campo fijan una combinación de L y E: mantenga
una. La forma de deriva-difusión con fC'(0) no es utilizable por encima de E·d/Vt
de unos 12 (multiplica cualquier error de la pendiente por exp(E·d/Vt)); use ahí
la forma con ⟨fC⟩. Los modelos de la tabla siguiente se muestran al marcar
**Advanced**.

| Modelo | Ecuación | Supone |
|---|---|---|
| Portador minoritario, solo difusión | 15 | sin campo, un contacto extractor y uno recombinante |
| Portador minoritario, campo uniforme | 17 + 18 | añade un campo de arrastre uniforme |
| Ambipolar, sin recombinación en las interfaces | 20 | absorbedor intrínseco, ambas interfaces limpias |
| Ambipolar, recombinación posterior | 25 | Sf = 0, velocidades de extracción iguales |
| Ambipolar, general | 23 + 24 | cuatro velocidades de interfaz independientes |

El modelo de arrastre de portadores minoritarios y los modelos ambipolares de
difusión describen situaciones **mutuamente excluyentes**: un campo sin apantallar
frente a un campo apantallado por iones móviles. Aplicar los dos al mismo espectro
en cortocircuito es inconsistente. El programa no elige; eso es un juicio físico
sobre el dispositivo.

El caso dependiente del campo usa la longitud acortada L* de la ec 18 de arriba, y
en el límite de campo fuerte se reduce a la ec 19, que se invierte directamente
para S_ext a partir de una fc(0) medida sin ningún ajuste. Ese es el camino a usar
con una serie en polarización, ya que ℰ cambia con la polarización.

### Acoplamiento con la medición, al nivel de la IQE

```
IQE(λ) = ∫ fC(x) · G(x, λ) dx        sobre el absorbedor, G normalizada a 1
EQE(λ) = A_active(λ) · IQE(λ)
```

usando el perfil de generación del TMM. Escrita como ⟨fC⟩_G, la integral es
independiente del paso de integración y devuelve exactamente 1 cuando fC ≡ 1, así
que la segunda línea reproduce la propia absortancia de la herramienta. La
aproximación de Beer-Lambert ha desaparecido, ya que se usa el perfil de
interferencia real.

**El ajuste trabaja al nivel de la IQE.** El modelo devuelve
`⟨fC⟩_G` y la medición entra como `EQE / (1 − R − T − A_par)`, donde
`1 − R − T − A_par` es la absortancia propia del absorbedor, que el cálculo de la
matriz de transferencia ya conoce.

La razón es que fC(x) es una magnitud de transporte: dice qué fracción de los
portadores generados a la profundidad x llega a un contacto, y nada sobre cuántos
se generaron. Pedirle a un modelo de fC que reproduzca una EQE es pedirle que dé
cuenta también de la óptica, cuando la óptica ya se conoce y sencillamente puede
dividirse fuera de la medición.

Las dos no son un reescalado la una de la otra. Los residuos al nivel de la IQE
llevan un peso 1/A_active, así que el borde de banda, donde la absortancia es
pequeña y el modelo óptico es menos seguro, cuenta mucho más de lo que contaba.
Ese es el peso correcto para una pregunta sobre transporte, y es la razón de que
se descarten los puntos cuya absortancia modelada cae por debajo de
`MIN_A_ACTIVE_FOR_IQE`. El paisaje de coste y la exportación siguen al ajuste
hasta ese mismo nivel.

`MIN_A_ACTIVE_FOR_IQE` vale 0.05, y el número viene de lo que ocurre pasado el
borde de absorción. Allí la absortancia modelada del absorbedor se derrumba en unas
pocas decenas de nanómetros, mientras que la EQE medida tiene una cola que no cae
tan deprisa, porque la k tabulada deja de caer por debajo de la banda prohibida y
el modelo deja por tanto de absorber antes que el dispositivo. Dividir una por la
otra produce valores de IQE de decenas o centenas, que describen la distancia entre
el modelo y la medición y no algo sobre la colección. El número de puntos
descartados y la banda que ocupaban se informan con el ajuste, y el rango de
longitudes de onda del ajuste en la pestaña es el control deliberado si se quiere
otro corte.

### Valores iniciales

Toda velocidad de extracción empieza en 1e6 cm/s, la escala de la velocidad
térmica. La curva inicial es por tanto plana en 1, y cualquier desviación de ella
en el resultado ajustado es algo que puso la medición y no algo que arrastrara el
punto de partida. Las velocidades de recombinación S, Sf y Sb conservan sus
propios valores por defecto, ya que suponerlas grandes sería suponer un
dispositivo malo.

### El ajuste, y por qué dos parámetros

Como mucho flotan dos parámetros a la vez, y la interfaz lo impone. Esto no es
arbitrario. En forma adimensional el modelo ambipolar simétrico depende
exactamente de dos grupos,

```
u = d/La                 espesor en longitudes de difusión
w = Da/(La·S_ext)        extracción frente a transporte
```

El caso con recombinación posterior añade s = La·Sb/Da, tres grupos. El caso
general tiene cinco (u más cuatro velocidades escaladas por Da/La), así que un
único espectro en cortocircuito no puede determinarlos todos: fije lo que sepa y
deje flotar como mucho dos. Separar cuatro velocidades de interfaz necesita más
datos, por ejemplo iluminación frontal frente a posterior o una serie en
polarización.

### Diagnósticos

Antes de cualquier conclusión sobre transporte, el ajuste informa la mayor fC que
la óptica permite, EQE/A_active. **Si eso supera 1, el ajuste da una advertencia y
sugiere revisar la definición del apilamiento.** El ajuste señala además los
parámetros que descansan sobre un límite (un tope, no un valor) y los parámetros
cuya incertidumbre supera su valor.

### Dominio de validez

Toda forma cerrada de aquí supone que cada contacto extrae más rápido de lo que
recombina, S_ext ≥ S en la misma interfaz. Fuera de eso, los coeficientes σ cambian
de signo y fC puede salirse de [0,1]. Esa condición es la que hay que comprobar
cuando un modelo devuelve una eficiencia de colección que no debería poder
devolver. La pestaña avisa cuando un conjunto de parámetros la cruza.

### Restringir el ajuste a fC(0) y fC′(0)

El análisis de absorción fuerte de la pestaña de IQE mide exactamente dos
propiedades de fC(x), a partir de

```
IQE ≈ fC(0) + fC′(0)·⟨x⟩
```

Esos son el valor y la pendiente del mismo fC(x) que modela esta pestaña, así que
exigir al modelo que los reproduzca obliga al modelo de transporte, al perfil de
generación del TMM y al análisis en el límite lineal a concordar entre sí. La
casilla hace eso.

**La pendiente se toma frente a ⟨x⟩.** El desarrollo de arriba es
exacto a primer orden en ⟨x⟩, el primer momento del perfil de generación. α⁻¹ es
el caso particular de Beer-Lambert semiinfinito en el que ⟨x⟩ resulta ser igual a
1/α (absorción fuerte).

**Lo ponderado es lo predeterminado.** Los dos números se añaden como puntos de
datos extra, cada uno dividido por su propia sigma medida, así que la restricción
pesa exactamente lo que dice su barra de error. Esto importa porque fC′(0) a menudo
no está resuelto en absoluto, y una restricción estricta impondría entonces un
número compatible con cero como si se conociera. El modo estricto está disponible
para cuando la pareja está bien resuelta y el objetivo es recortar el número de
parámetros.

**Modelos ambipolares: solo La.** En el caso ambipolar fC(x) =
fC(0)·cosh(x/La) + fC′(0)·La·sinh(x/La), hagan lo que hagan las interfaces: las
velocidades de las ecuaciones 20, 23 y 25 solo deciden cuánto valen fC(0) y fC′(0).
Con la casilla marcada en un modelo ambipolar, los dos números medidos se toman por
tanto como exactos, La es el único parámetro libre y todas las casillas de ajuste
quedan en gris, con la de La mostrada como marcada. Solo los límites de La y el
rango de longitudes de onda del ajuste siguen siendo editables; los demás
parámetros no se usan, y tus propias marcas de ajuste vuelven al desmarcar la
casilla. La elección entre ponderado y estricto no se aplica. Los demás modelos
conservan la restricción ponderada o estricta descrita aquí. Esta es la solución
general, así que para los modelos simétrico (ec. 20) y de recombinación posterior
(ec. 25) omite la condición adicional que cada uno impone en las interfaces; la
tabla siguiente dice cuántos parámetros eliminarían esas condiciones.

**Cuántos parámetros elimina.** Menos de los que sugiere la lista de parámetros,
porque los modelos tienen menos grados de libertad independientes que parámetros:

| modelo | grupos adimensionales | libres tras las restricciones |
|---|---|---|
| ec 20 ambipolar simétrico | 2 | **0** |
| ec 15 difusión | 3 | 1 |
| ec 25 ambipolar posterior | 3 | 1 |
| ec 17 arrastre–difusión | 4 | 2 |
| ec 23 general | 3 bien determinados | 1 |

La ec 20 se colapsa por completo. Su cociente

```
fC′(0)/fC(0) = −tanh(u/2)/La,     u = d/La
```

contiene solo La y es estrictamente monótono, así que La es único; fC(0) fija
entonces el denominador, y el denominador es lo único más de lo que depende fC(x).
Con d conocido del ajuste a la reflectancia, las dos mediciones determinan fC(x)
sin más. Ya no es un ajuste sino una predicción que el espectro de EQE reproduce o
no reproduce.

**D y Da no pueden ser nunca libres.** fC(x) es invariante bajo un reescalado común
del coeficiente de difusión y de todas las velocidades, de forma exacta, en los
cinco modelos, porque cada uno entra solo a través de cocientes adimensionales de
la forma D/(L·S). El coeficiente de difusión es por tanto *exactamente* degenerado
con las velocidades de extracción y recombinación, no simplemente correlacionado
con ellas, y ajustarlo junto a ellas devuelve lo que casualmente favoreciera el
punto de partida del optimizador. Fíjelo y ajuste las velocidades, o al revés,
pero nunca las dos cosas.

**Cuando el modelo no puede alcanzar la medición.** Tanto fC(0) como fC′(0) llevan
el mismo denominador, así que cambiar la velocidad de extracción desliza la pareja
a lo largo de un rayo recto que pasa por el origen y cuya pendiente depende solo de
La. Unos contactos perfectos ponen la pareja en el extremo lejano de ese rayo;
pasar de ahí exigiría una velocidad de extracción negativa, un contacto que inyecta
en vez de colectar. La frontera del conjunto alcanzable es por tanto el límite de
recombinación en volumen, y una pareja medida fuera de ella dice que la colección
cae abruptamente cerca de la superficie mientras casi no se pierde nada en total,
cosa que el modelo prohíbe. La pestaña informa el modelo como excluido y no ajusta,
porque un ajuste restringido a un objetivo inalcanzable no mide nada.

**Ese veredicto está en sigmas.** fC(0) y fC′(0) son mediciones con
barras de error y la frontera es curva, así que una pareja cuyos valores centrales
caen fuera puede seguir siendo alcanzable moviendo los dos algo más de una sigma.
La pestaña minimiza el desajuste normalizado en sigmas sobre todos los parámetros y
excluye un modelo solo pasadas tres sigmas. Un dispositivo que quede fuera de una
frontera en sus valores centrales pero sea compatible a una o dos sigmas es una
tensión que conviene señalar, no una refutación.

**Una salvedad que va junto a los números.** fC′(0) es la magnitud que absorbe el
error de calibración de las constantes ópticas. Escalar la k del absorbedor
reescala el eje ⟨x⟩, dejando en paz la ordenada al origen y multiplicando la
pendiente por el mismo factor, así que un error sistemático en la k del absorbedor
se propaga casi por completo a fC′(0) y desde ahí a lo que la restricción
determine. Compruebe el residuo Kramers-Kronig del absorbedor en la pestaña
Consistencia antes de leer como física una La obtenida con restricción.

---

## 5. Constantes ópticas (n, k)

Es una ventana que se abre desde el menú **Obtención de n,k** de la
barra de herramientas, a la derecha de Fuentes, y no una pestaña: se usa una vez
por material nuevo, no una vez por análisis. El menú tiene dos entradas. **A
partir de R y T medidas** ajusta las dos constantes a una medición de la película
real. **Kramers-Kronig** transforma una constante que ya tiene en la otra. La
primera produce entradas de la base de datos; la segunda las comprueba.

![n y k de uno de los absorbedores incluidos. k se dibuja en escala logarítmica, que es la única escala en la que un conjunto de datos con suelo en 1e-3 se ve distinto de uno que cae limpiamente hasta 1e-6.](figure:nk)

**Más allá de los datos de una columna.** Un material con brecha se prolonga más allá de la última longitud de onda de su fuente con k = 1e-8, el piso hasta el que cuenta la calificación sub-brecha, y n mantenido en su último valor. Mantener constante el último k haría que una columna de C₆₀ que termina en 999 nm con k = 0.011 absorbiera así en todo el infrarrojo. Los metales, los conductores transparentes y otros absorbentes de portadores libres (por su estante en Fuentes, o k mayor que 0.05 y sin bajar en el extremo rojo, como el PEDOT:PSS) no se prolongan: sus portadores libres absorben más hacia el infrarrojo, así que el rango de cálculo se recorta a sus datos y la línea de estado dice qué capa lo recortó.

**Importar datos crudos.** El menú de obtención de n,k tiene "Importar datos crudos": n y k tabulados de un archivo (longitud de onda, n, k) o de dos (longitud de onda y n, luego longitud de onda y k, combinados en su rango común). Cada uno se lee con el mismo selector de columnas que R y T, que pregunta la unidad de la abscisa (nm, µm, Å, eV o cm⁻¹) y muestra los números convertidos. El resultado se dibuja como la ventana Fuentes dibuja n,k, con "Añadir a la base de datos actual" sobre el gráfico.

### 5.1 A partir de R y T medidas

Cada capa del apilamiento necesita una n y una k, y esas vienen normalmente de una
tabla publicada medida sobre la película de otra persona. El desajuste es
invisible hasta que algo más adelante se vuelve imposible. Esta pestaña cierra el
círculo: mida la capa desnuda sobre su sustrato en una esfera integradora, ajuste
sus propias constantes, y póngalas en la base de materiales para que el
apilamiento las use.

**Qué se ajusta.** No una tabla de n y k, sino una función dieléctrica construida
con osciladores:

```
ε(E) = ε∞ + Σ términos de Tauc-Lorentz + Drude
```

El término de Drude lleva los portadores libres, que en un óxido conductor son lo
que hace subir k y bajar n hacia el infrarrojo. Cada término de Tauc-Lorentz lleva
un borde de absorción interbanda; su propiedad definitoria es que ε₂ es
idénticamente cero por debajo de la banda prohibida, cosa que un oscilador de
Lorentz corriente no puede hacer. ε∞ hace de sustituto de los osciladores por
encima de la ventana medida.

**Por qué un modelo y no una inversión punto a punto.** Dos mediciones y dos
incógnitas por longitud de onda parecen un problema resuelto, y es lo que hace un
guion rápido. Tiene tres modos de fallo:

- *No es de valor único.* La aplicación (n, k) → (R, T) se pliega cerca de los
  extremos de interferencia, así que dos parejas distintas reproducen la misma
  medición. Un solucionador punto a punto elige la raíz a la que esté más cerca su
  conjetura inicial, y la respuesta salta de rama en rama de una longitud de onda
  a la siguiente. En este proyecto eso produjo un ITO cuya n parecía subir hasta
  3.5 en el infrarrojo, enteramente un artefacto de arrastrar cada conjetura hasta
  la longitud de onda siguiente.
- *No tiene restricción de causalidad.* Nada ata la n de una longitud de onda a la
  k de otra, así que el ruido aterriza directamente en la respuesta y el resultado
  puede violar Kramers-Kronig mientras ajusta los datos a la perfección.
- *No se puede extrapolar.* Una tabla que se acaba donde se acabó la medición es
  exactamente lo que produce colas planas sostenidas como la descrita en
  **Problemas conocidos de los datos** más abajo.

El modelo de osciladores no tiene ninguno de estos: cada término es causal por
construcción, así que ε₁ y ε₂ son un par de Kramers-Kronig de forma analítica y no
numérica; un puñado de parámetros describe cientos de longitudes de onda, así que
el ruido se promedia en vez de propagarse; y extrapola según la física y no según
la última fila tabulada.

**Los tres ajustes que no se pueden adivinar.** Cómo se operó el instrumento cambia
el modelo directo, y equivocarse en uno de ellos produce un ajuste que converge
limpiamente a las constantes equivocadas. Dos de los tres se pueden comprobar
contra los datos en vez de darlos por buenos:

- **Geometría de la reflectancia**, de superficie frontal o total. Una película
  cuyo índice supere al del sustrato no puede hacer que la reflectancia *total*
  caiga por debajo del valor propio del sustrato desnudo, alrededor del 8% para el
  vidrio: en un punto de media onda la película es una capa ausente y refleja
  exactamente como el vidrio desnudo, y en un punto de cuarto de onda refleja más.
  Una curva medida que baje del 8% es por tanto una medición de superficie
  frontal, sea cual sea el nombre que le diera el instrumento. La pestaña avisa
  cuando el ajuste y los datos discrepan.
- **Referencia de la transmitancia**, absoluta o referida a un portaobjetos
  desnudo. En un punto de media onda la película solo puede costar su propia
  absorción, unos pocos por ciento para un conductor transparente. Si leer la
  curva como referida al sustrato implica allí un coste mucho mayor, es absoluta.
- **Cara iluminada.** La transmitancia es la misma desde cualquiera de los dos
  lados. La reflectancia no, en cuanto la película absorbe.

**El factor de calibración de la reflectancia** es un diagnóstico, desactivado por
defecto. Una reflectancia que lea uniformemente baja es indistinguible de una
película con índice de refracción bajo, y el ajuste bajará tan contento la n y
subirá el espesor para compensar, produciendo un ajuste de aspecto excelente que
está mal en las dos cosas. Activar el factor y ver que vuelve cerca de 1.00 es
evidencia de que la reflectancia es sólida. Verlo volver lejos de 1.00 dice que
quien discrepa es el instrumento y no la película. No es una corrección que se
aplique y se olvide: un multiplicador libre sobre una de las dos mediciones puede
absorber señal real, así que un valor lejos de 1.00 es una razón para volver a
medir.

**Longitud de coherencia**, en la fila de la dispersión gaussiana de
espesor. Un espectrofotómetro informa cada longitud de onda como una banda fijada
por su rendija, y una banda de ancho Δλ tiene una longitud de coherencia
L_c = λ²/Δλ: una banda de 2 nm a 550 nm da unos 150 µm. Con la casilla marcada, R
y T se promedian sobre esa banda en cada longitud de onda, que es lo que la luz
parcialmente coherente hace con las franjas de una película. Las franjas se
desvanecen cuando el recorrido de ida y vuelta 2nd es una fracción apreciable de
L_c, así que para una película de menos de un micrómetro no cambia nada, y para
una de decenas de micrómetros decide si el modelo tiene franjas o no. Donde la
banda contiene unas diez franjas, la película se resuelve como totalmente
incoherente, que es exactamente ese límite. Es una propiedad del instrumento, se
fija a partir de su ancho de banda y nunca se ajusta.

**Espesor.** Con él libre, el ajuste determina bien n·d y lo separa en n y d
usando la amplitud de la reflectancia, que es el asidero más débil. Si el espesor
se ha medido de forma independiente, fíjelo: ajustar una magnitud que ya midió es
lo primero por lo que preguntará un revisor. Cuando los dos discrepan, la
validación de ida y vuelta de más abajo es lo que le dice si la discrepancia es
real o un artefacto del ajuste.

**Lea primero los residuos por banda.** Están al lado del resultado y no detrás de
un botón, porque un ajuste que es bueno en todas partes salvo en una banda está
diciendo algo concreto sobre esa banda, mientras que uno uniformemente mediocre
significa que el modelo es demasiado pequeño o que la muestra no es una única
película uniforme. Ninguna de las dos cosas se ve en las propias curvas de R y T,
donde las dos parecen bien.

**Cuánto vale la elección del sustrato.** Sustituir un vidrio por otro mueve el
espesor ajustado unos 2 nm y deja alrededor de 0.7 pp de residuo, que es del mismo
tamaño que la diferencia entre conjuntos de datos publicados en competencia para
la película. Elija el portaobjetos que se usó de verdad.

**Validación.** `tests/validate_nk_extract.py` construye R y T a partir de un
modelo conocido a un espesor conocido y comprueba que los dos vuelven, con cada
uno de los tres convenios de medición. Con datos limpios, n y k vuelven con
precisión de máquina y el espesor con 0.00 nm; con 0.2 pp de ruido, el nivel que
entrega una esfera integradora real, el espesor vuelve dentro de 0.06 nm.
`tests/validate_oscillator.py` comprueba la ε₁ de Tauc-Lorentz en forma cerrada
contra una transformada numérica de Kramers-Kronig de su propia ε₂, y concuerdan
dentro de 5×10⁻⁶.

### 5.2 Kramers-Kronig

Calcula una constante óptica a partir de la otra:

![La n medida frente a la n que la transformada implica solo a partir de k. La distancia entre ambas es lo que informa la calificación de consistencia.](figure:kk)

```
n(ω) − 1 = (2/π) P ∫₀^∞ ω′k(ω′)/(ω′² − ω²) dω′
k(ω)     = −(2ω/π) P ∫₀^∞ (n(ω′) − 1)/(ω′² − ω²) dω′
```

El valor principal se evalúa por sustracción de la singularidad: el integrando
menos su valor en el polo es regular y se integra por trapecios, la singularidad
evitable se rellena con el límite h′(ω)/2ω, y el término sustraído se vuelve a
sumar en forma cerrada.

### La dirección importa

k → n está bien condicionada; n → k no. Contra un oscilador de Lorentz con
constantes en forma cerrada sobre la misma ventana, los errores medios son 5×10⁻⁴
y 3×10⁻² respectivamente, separados por unos dos órdenes de magnitud. El peso
ω′k(ω′) suprime la contribución ausente del infrarrojo lejano; el integrando (n−1)
no. Use n → k como comprobación de sensatez, no para generar valores de base de
datos.

### Anclaje, que casi siempre hace falta

Las relaciones exactas integran de 0 a ∞. Sobre una ventana de 325 a 1000 nm el
peso espectral ausente es la mayor parte de la integral, así que la transformada
simple devuelve valores cercanos a n = 1 para materiales cuyo índice real es 2 o
más. La forma con una sustracción lo arregla:

```
n(ω) − n(ω₁) = (2/π)(ω² − ω₁²) P ∫ ω′k(ω′) dω′ / [(ω′² − ω²)(ω′² − ω₁²)]
```

que por fracciones parciales es el resultado simple desplazado rígidamente a
través de un índice conocido. Basta con una n conocida de forma independiente en
una longitud de onda transparente. El anclaje recorta el residuo contra los
valores tabulados de 4 a 10 veces.

### Comprobación de consistencia

Con un material de la base de datos como entrada, se superpone el valor tabulado
de la constante calculada y se informa el residuo, tanto sobre la ventana completa
como sobre el 80% central. Los residuos tienen su máximo en los bordes de la
ventana para todos los materiales, que es donde más contribuye el espectro no
medido, así que **juzgue por el valor central**. Un residuo central grande
significa que la n y la k de ese archivo no son consistentes con Kramers-Kronig, y
toda R, T y Tf calculada a partir de ahí hereda el error.

### Devolver los resultados

"Añadir a los materiales del apilamiento" registra el par calculado como una capa
seleccionable de inmediato, en su propia malla de longitudes de onda. "Guardar la
base de materiales como" escribe todo, incluidas las adiciones en tiempo de
ejecución, en la disposición emparejada `<Nombre>_n`/`<Nombre>_k` que lee el
cargador. Llamar a ese archivo `nk_data.xlsx` junto al ejecutable hace que se
cargue automáticamente al arrancar, con preferencia sobre el incluido por defecto.

Un resultado de Kramers-Kronig es siempre algo más estrecho que su entrada, porque
se recortan los puntos del borde, donde el error de truncamiento es peor. Fuera de
su propio rango un material se fija a sus valores extremos, así que mantenga el
rango de cálculo dentro del solapamiento; la herramienta avisa cuando no lo
estaría.

---

## 6. Consistencia

Ejecuta todas las autocomprobaciones que la herramienta puede hacer y las informa
juntas, primero los fallos. No calcula física propia: lee resultados que las otras
pestañas ya produjeron y los califica. Eso es deliberado, porque una comprobación
que volviera a deducir un número podría discrepar de la pestaña que lo informó y no
habría manera de saber cuál tiene razón.

Pulse **Ejecutar todas las comprobaciones** después de calcular un apilamiento, y
otra vez después de ejecutar un análisis de IQE. Todo aquello a lo que le falte su
entrada se informa como `n/a` en vez de darse por aprobado.

La comprobación de que k sigue bajando por debajo de la brecha lee solo el rango medido del absorbedor. El mensaje nombra el material y explica el límite: un tramo constante de más de 20 nm falla, porque una cola de banda real cambia k al menos un 1.7% por nm. Un fallo indica terminar ahí el rango del análisis IQE o elegir otros datos para el absorbedor.

### Por qué existe esta pestaña

Casi todos los números equivocados que ha producido esta herramienta vinieron de
una entrada equivocada, no de un ajuste equivocado. Una capa que falta en el
apilamiento, unas constantes ópticas que describen otra banda prohibida, una
columna rellenada en el libro de materiales: ninguna de esas cosas hace que un
ajuste falle. Hacen que converja y devuelva algo plausible. Las comprobaciones de
abajo están elegidas para detectar esa clase de problema, y cada una se valida
inyectando el fallo que dice detectar y confirmando que salta
(`tests/validate_checks.py`).

### Dos clases de comprobación

**Las comprobaciones duras** violan una ley de conservación o una definición, así
que un fallo significa que algo está definitivamente mal: absortancia fuera de
[0, 1], una EQE mayor que la luz que el modelo dice que absorbió el absorbedor,
energía que no se conserva.

**Las comprobaciones blandas** comparan un número contra un umbral que es un
juicio y no una ley: un R² de ajuste por debajo de 0.95, un desajuste de banda
prohibida de 30 meV. Una advertencia ahí significa mire, no que el resultado sea
nulo.

Cada comprobación declara su umbral en la columna Detalle y qué hacer al respecto
en el panel de abajo. Seleccione una fila para leerlo.

### Qué se comprueba

| Grupo | Comprobación | Falla cuando |
|---|---|---|
| Modelo óptico | Conservación de la energía | \|R+T+ΣA−1\| por encima del 2% |
| Modelo óptico | Sin absortancia de capa negativa | alguna capa por debajo de 0 |
| Modelo óptico | R, T dentro de [0, 1] | R+T por encima de 1 |
| Modelo óptico | Tf dentro de [0, 1] | la R del apilamiento truncado llega a 1 |
| Medición frente a modelo | **EQE ≤ A modelada del absorbedor** | más del 2% de los puntos la violan |
| Medición frente a modelo | La fracción absorbida se mantiene positiva | más del 2% de los puntos en 0 o por debajo |
| Medición frente a modelo | R+T medidas ≤ 1 | más del 1% de los puntos lo superan |
| Medición frente a modelo | IQE ≤ 1 | más del 5% de los puntos lo superan |
| Medición frente a modelo | La R modelada coincide con la R medida | RMSE por encima de 0.05 |
| Medición frente a modelo | Conservación de la energía en el cálculo propio de este dispositivo | peor error por encima del 2% |
| Medición frente a modelo | El ajuste de espesor se detuvo en un mínimo, no en un límite | un espesor ajustado descansa sobre un límite |
| Ajustes de colección | fc(0) dentro de [0, 1] | fuera |
| Ajustes de colección | fc(0) determinada por los datos, no por la elección de ventana | dispersión sistemática por encima de 0.15 |
| Ajustes de colección | fc′(0) negativa | positiva |
| Ajustes de colección | Calidad del ajuste fuerte | R² por debajo de 0.85 |
| Ajustes de colección | ⟨fc⟩ ≤ 1 | por encima de 1.05 |
| Ajustes de colección | Energía de Urbach plausible | fuera de 5 a 200 meV |
| Ajustes de colección | fc(0) se mantiene por debajo de 1 dentro de su barra de error | fc(0) más su error total supera 1 |
| Ajustes de colección | El ajuste informó un problema | el ajuste devolvió una advertencia propia |
| Constantes ópticas | La banda prohibida medida coincide con la n,k tabulada | desajuste por encima de 50 meV |
| Constantes ópticas | La k tabulada sigue cayendo por debajo de la banda prohibida | constante durante más de 20 nm |
| Constantes ópticas | Consistencia Kramers-Kronig | RMSE central por encima de 0.25 |
| Constantes ópticas | La absorción sub-gap no es un suelo | el conjunto de datos de una capa se aplana por debajo de su propio borde |
| Constantes ópticas | Las constantes ópticas cubren el rango calculado | la n,k de una capa queda fijada más allá del final de sus propios datos |
| Constantes ópticas | El espectro cubre el rango calculado | el iluminante se acaba dentro del rango calculado |
| Balance de fotocorriente | El balance cierra | residuo por encima del 1% de la incidente |
| Compilación y datos | Los datos incluidos coinciden con esta compilación | el hash de un archivo incluido difiere del registrado al compilar |

### La que más importa

**EQE ≤ absortancia modelada del absorbedor.** Un dispositivo no puede colectar
más electrones que fotones absorbió el absorbedor, así que una EQE medida por
encima de la A modelada de la capa activa es prueba de que el modelo óptico está
mal, con independencia de todos los ajustes que vengan después. Es la única
comprobación que pone a prueba la arquitectura del apilamiento en sí, y es la que
salta cuando falta una capa, está mal etiquetada, o tiene las constantes ópticas
equivocadas.

Corríjalo antes de citar fc(0), A_par o el balance de pérdidas, porque los tres
salen del mismo cálculo. Los puntos por debajo de EQE = 0.05 se excluyen: pasado
el borde de absorción el cociente es ruido dividido por ruido.

### Dos umbrales que deliberadamente no son los usados en otras partes

Los **límites de Urbach aquí son de 5 a 200 meV**, no los 10 a 40 meV del semáforo
de la pestaña de IQE. La ventana estrecha es una expectativa de perovskita y no
pertenece a una comprobación pensada para ser agnóstica respecto del material.
Fuera de 5 a 200 meV, en cambio, no se está midiendo la cola de banda de ningún
material y el ajuste se ha enganchado a otra cosa, lo que es una afirmación sobre
el ajuste y no sobre el material.

La **prueba de la k sub-gap busca la propia racha plana** en vez de comparar k a lo
largo de una ventana fija. Una columna rellenada mantiene un solo valor, y
encontrar dónde empieza eso es lo que le dice dónde recortar. Una ventana fija es
fácil de engañar: en el absorbedor incluido el relleno empieza en 850 nm, así que
una ventana desde el borde de la banda prohibida hasta 100 nm más allá cae a
caballo de la transición, ve un factor de 97 y aprueba, mientras que la región que
el ajuste débil lee de verdad es enteramente constante.

El umbral viene de la física de una cola de banda. Con k ∝ exp(−(Eg−E)/E_U), el
cambio relativo de k por nanómetro es |dE/dλ|/E_U, que cerca de 850 nm es de
alrededor del 7% por nm para una cola de 25 meV y sigue siendo del 1.7% por nm para
una inusualmente ancha de 100 meV. Por debajo del 0.1% por nm no es por tanto una
cola de ninguna anchura.

### Exportación

**Exportar informe** escribe todo el conjunto como texto plano, incluidas las
comprobaciones que aprobaron y los umbrales contra los que se calificó cada una,
para que un resultado pueda archivarse junto con la evidencia de que fue
comprobado.

---

## Exportar datos

Todo botón "Exportar..." abre el mismo diálogo: marque las columnas, elija la
variable independiente y el paso, y escriba un `.txt` (separado por tabuladores) o
un `.csv` (separado por comas, UTF-8 con BOM para que Excel lea los superíndices).

### Nombres de columna

Dos clases de paréntesis, y la regla es mecánica:

| Paréntesis | Significa | Ejemplo |
|---|---|---|
| redondo | de qué depende la magnitud | `Total reflectance (λ)` |
| cuadrado | en qué se mide la magnitud | `Absorption coefficient (λ) [cm⁻¹]` |

La variable va inmediatamente después de la magnitud y antes de cualquier unidad.
La primera columna es la variable misma, `Wavelength [nm]` o `Photon energy [eV]`.

Las magnitudes que existen una vez por apilamiento se nombran por su **papel**, no
por el material que lo ocupa en ese momento: "que llega al absorbedor", no "que
llega a MAPIK". Un nombre de papel significa lo mismo en todos los apilamientos,
así que la misma columna se alinea entre exportaciones de dispositivos distintos y
no se renombra sola cuando cambia la capa activa. Qué material era queda registrado
en la cabecera del archivo. Las columnas por capa son la excepción y sí nombran el
material, ya que un índice de capa por sí solo no dice nada.

### Longitud de onda o energía de fotón

```
E = hc/λ,   hc = 1239.841984 eV·nm
```

Cambiar a energía reordena las filas de forma ascendente en energía, lo que las
invierte, y renombra cada columna de `(λ)` a `(E)`. Nada más cambia: los mismos
valores, indexados de otro modo. La opción se ofrece solo donde significa algo, así
que la exportación de fC(x), cuya variable es una posición dentro del absorbedor,
no la muestra.

### Paso

Por defecto el archivo se escribe en la malla en la que se calcularon los datos,
que para una medición es su propia malla de instrumento y puede no ser uniforme.
Marque "Remuestrear a un paso uniforme" para escribirlo en su lugar con un paso
fijo, por interpolación lineal. Eso es lo que permite comparar fila a fila dos
mediciones tomadas en mallas distintas, y lo que quieren la mayoría de los
programas de gráficos.

El paso no puede fijarse más fino que la malla calculada. Interpolar por debajo de
ella no recupera detalle, lo inventa. El remuestreo siempre queda registrado en la
cabecera del archivo, con los recuentos de puntos original y final, así que un
archivo remuestreado no puede confundirse con una salida cruda.

### Cabecera

Todo lo que está por encima de los nombres de columna es una línea de comentario
`#` que registra qué produjo el archivo: el apilamiento con sus espesores, qué capa
era el absorbedor, el rango de longitudes de onda, el tratamiento de la lámina y de
la rugosidad, el archivo de materiales, y para una exportación de IQE el
dispositivo, el método de IQE, los espesores ajustados con los que quedaron fijados
en un límite, Eg,PV y fC(0) con su barra de error.

---

## Informe para publicación

**Publicación...** en la barra de herramientas escribe un documento de Word
con lo que necesitan una sección de métodos y su información de soporte, para que
nada de ello tenga que copiarse a mano de las pestañas. Un diálogo lista las
partes que pueden contribuir y marca las que tienen un resultado; una parte que
aún no tiene nada que informar aparece en gris y dice por qué.

| Parte | Qué informa |
|---|---|
| Software y método | La versión, y el artículo del método, citado |
| Apilamiento óptico | Cada capa con su conjunto de datos, espesor y tratamiento, la grilla de longitudes de onda, la iluminación, la rugosidad y la dispersión de espesor |
| Constantes ópticas y sus fuentes | La publicación de cada conjunto de datos con su DOI como enlace, cómo se verificó su procedencia, sus calificaciones de Kramers-Kronig y por debajo de la brecha y su rango |
| Resultados de funcionamiento solar | Las fotocorrientes, incluida Jsc,EQE cuando se ha calculado fC(x), y la fotocorriente absorbida en cada capa |
| Ajuste R / T | Los espesores ajustados, el costo y cualquier parámetro que se detuvo en su límite |
| Análisis de IQE | Por dispositivo, fC(0) con sus errores estadístico y sistemático, fC'(0), la eficiencia de colección media, la energía de Urbach y las ventanas de ajuste, y si fueron compartidas |
| Modelo de colección fC(x) | El modelo y su ecuación, cada parámetro con su error y si fue ajustado, y la ventana de longitudes de onda del ajuste |
| Obtención de n,k, Kramers-Kronig, SEM | El ajuste por osciladores, la transformada y las interfaces trazadas, cuando se usaron |

Las opciones agregan las figuras tal como están en pantalla (redibujadas con el
tema claro para imprimir), la nota de procedencia completa de cada conjunto de
datos y un borrador del párrafo de métodos con los números de referencia en su
lugar. El borrador es un punto de partida para editar, no un texto para pegar sin
leer.

Las referencias se numeran por orden de primera cita. Junto al `.docx` el informe
puede escribir las mismas referencias como BibTeX (`.bib`), RIS (`.ris`) y una
lista simple de DOI (`_DOIs.txt`): "Add Item by Identifier" de Zotero, Mendeley y
EndNote toman un DOI y descargan ellos mismos el registro completo, lo cual es más
fiable que cualquier registro que este programa pudiera escribir.

"Comprobaciones de consistencia" ejecuta las comprobaciones al escribir el informe y lista cada advertencia y cada fallo con lo que encontró y qué cambiar, y cuántas comprobaciones pasaron.

## 7. Acerca de

Autores, instituciones, cómo citar, y el informe del entorno.

**Cita.** El análisis de colección y los modelos fC(x) implementan:

> Taretto, K.; Heffner, H.; Bautista-Quijano, J. R.; Córdoba, M.; Olguín, E.;
> Bou, A.; Du, Y.; Rivkin, B.; Vaynzof, Y. Simple Detection of Imperfect Charge
> Extraction at Contacts – Application to Perovskite Solar Cells.
> *Adv. Energy Mater.* **2025**, *15* (48), e04734.
> https://doi.org/10.1002/aenm.202504734

Cítelo para fC(0), fC'(0), la extracción de Urbach y los modelos fC(x). La
implementación de la matriz de transferencia y la corrección de Tf son propias de
esta herramienta y no necesitan una cita aparte. "Copiar la cita" pone la
referencia en el portapapeles en estilo ACS.

**Logotipos.** La pestaña los lee de una carpeta `logos/` junto al ejecutable, y
recurre a la copia incluida dentro de él. El nombre del archivo no tiene que ser
exacto: cualquier imagen que contenga "ifw" o "leibniz" se toma como el logotipo
del IFW, y cualquiera que contenga "probien", "unco" o "comahue" como el del Comahue (que
se muestra como Universidad Nacional del Comahue, PROBIEN CONICET
institute, con el logotipo de PROBIEN), así que
una descarga funciona con el nombre que le puso la institución. El nombre preferido
(`uncomahue_probien` para el Comahue) se busca en ambos lugares antes que cualquier
palabra clave, de modo que un logotipo antiguo que quedó en una carpeta `logos/` no
oculta uno más nuevo incluido en la compilación. Se aceptan `.png`,
`.jpg`, `.jpeg`, `.svg`, `.svgz` y `.webp`. La relación de aspecto no importa: los
dos se escalan dentro de una caja común, así que un logotipo ancho y un emblema
cuadrado acaban con el mismo peso visual. Hasta que haya un archivo, la pestaña
muestra un marcador que nombra lo que quiere.

Se cargan en vez de incrustarse a propósito. Un logotipo es la marca registrada de
la institución, y la aplicación no debería llevar una copia que no le entregaron.

**Informe del entorno.** Versión y compilación, integridad de los datos,
versiones de Python, NumPy, SciPy, Matplotlib y openpyxl, y el libro de materiales
en uso (nombre del archivo, número de materiales y cobertura en longitud de onda).
Omite lo que no cambia ningún número: la carpeta desde la que
se ejecuta el programa, los archivos de logotipo, el tema y la versión de Qt.
"Copiar este informe" lo pone en el portapapeles.

Vale la pena usarlo. La mayor parte de lo que hace difícil reconstruir un resultado
un año después no es la física sino el contexto: qué ejecutable, qué archivo de
materiales, si las constantes ópticas eran las incluidas o un libro dejado junto al
exe. Pegue el informe al lado de cualquier número que conserve.

---

## Distribución: qué impide esto y qué no

### ¿Puede alguien reconstruir este programa a partir del .exe?

**Sí, y no es difícil.** Vale la pena decirlo claramente, porque construir sobre
una suposición equivocada aquí es peor que saber dónde está uno.

Un ejecutable de PyInstaller es un programa normal con un archivo comprimido
añadido al final. El archivo tiene un marcador localizable, y herramientas públicas
lo extraen entero en segundos: cada módulo como bytecode de Python, más cada
archivo de datos incluido tal cual. Los nombres de función, los nombres de clase y
la estructura del programa sobreviven intactos, porque el bytecode los necesita
para ejecutarse.

De ahí se siguen dos consecuencias específicas para esta herramienta:

- `DOCUMENTATION.md` se incluye como archivo legible, porque la pestaña
  Documentación lo muestra. Son 50 kB que describen el método entero, ecuaciones
  incluidas. Una persona competente podría reconstruir un equivalente que funcione
  solo a partir de ese documento, sin tocar el bytecode en absoluto.
- Todo lo que hay en la pestaña Consistencia y en el registro de cambios documenta
  no solo lo que hace la herramienta sino por qué se tomó cada decisión, que es la
  parte cara de rehacer.

### Qué está implementado

Tres cosas, ninguna de las cuales es protección anticopia, y todas útiles:

| Medida | Qué consigue |
|---|---|
| `LICENSE.txt` | Declara los términos. Copyright, uso permitido, requisito de citación, sin garantía |
| Sellado de compilación | Cada compilación lleva un id, una hora UTC y un licenciatario opcional, en la pestaña Acerca de y en la cabecera de cada archivo exportado |
| Manifiesto de integridad | De cada archivo de datos incluido se calcula un hash al compilar y se comprueba al ejecutar |
| Docstrings eliminadas | `optimize=2` quita el texto explicativo del bytecode congelado |

Compile para un destinatario concreto fijando antes el licenciatario:

```bash
set TMM_LICENSEE=A. Colleague, TU Dresden && pyinstaller build_v3.spec
```

Ese nombre queda entonces sellado en la pestaña Acerca de y en la cabecera de cada
archivo que exporte esa copia, así que una hoja de cálculo que aparezca en un sitio
inesperado puede rastrearse hasta su origen.

### Por qué no hay clave de licencia

Una comprobación de licencia, una fecha de caducidad, un código de activación y
una trampa anti-depuración comparten todos una propiedad: **la comprobación y el
secreto viven los dos en la máquina del usuario**. Quien tenga el ejecutable puede
encontrar la bifurcación que decide sí o no, y cambiarla. Esto no es una limitación
de una implementación concreta; es lo que pasa cuando el verificador está en manos
de la persona a la que se pretende restringir.

Añadir una compraría horas frente a una persona decidida, y le costaría cosas
reales: un colega bloqueado a mitad de un análisis, un resultado que no puede
reproducirse después de que caduque una licencia, y una falsa sensación de que el
programa está protegido cuando no lo está. El manifiesto de integridad también es
honesto al respecto: sus hashes están dentro del mismo binario que protegen, así
que detectan modificación accidental y casual, no manipulación deliberada.

### Qué protege de verdad el trabajo

- **Los términos de la licencia**, que hacen que el uso no autorizado sea
  denunciable en vez de meramente difícil. Para software académico este es el
  instrumento efectivo.
- **La publicación**, que el método ya tiene: *Adv. Energy Mater.* **2025**,
  *15* (48), e04734. La prioridad la establece el artículo, no el binario. Nótese
  el corolario: la física ya es pública, así que lo que protege el secreto
  alrededor del ejecutable es la implementación, no la ciencia.
- **No distribuirlo**, donde eso sea una opción. Nada se extrae de una copia que
  usted no entregó.
- **Compilar a código máquina** si necesita un listón más alto. Compilar con
  Nuitka en vez de PyInstaller produce C compilado en vez de bytecode de Python,
  lo que convierte la tarea de "extraer y leer" en "desensamblar". Es un aumento
  real del esfuerzo, no una imposibilidad, y es un cambio mayor en la compilación
  que cualquiera de los anteriores.

### Antes de distribuir siquiera

El trabajo hecho en una institución suele estar sujeto a las reglas de propiedad
intelectual de esa institución. Confirme la situación con el **IFW Dresden** y con
la **Universidad Nacional del Comahue** antes de dar el ejecutable a alguien fuera
de su propio grupo. Esa pregunta es previa a cualquier medida técnica de esta
página, y el aviso de copyright tal como está escrito nombra a los dos autores, lo
que puede no ser el cuadro completo.

---

## Fuentes de los materiales y cómo citarlas

Toda constante óptica del libro es la medición de alguien, y un resultado publicado
calculado a partir de ellas les debe una cita a esas mediciones. **Fuentes...** en
la barra de herramientas es donde conseguirla.

**Las atribuciones se hicieron comparando números.** Cada material se
comparó con el catálogo refractiveindex.info sobre el rango que ambos comparten, y
solo se registra una cita donde los valores coinciden. Los nombres de columna sí
sugieren autores, y esas sugerencias resultaron ser correctas dondequiera que
existe una coincidencia, pero una sugerencia no es una referencia: citar un
artículo porque el nombre de una columna se parece al de un autor mete una entrada
inverificable en la bibliografía de alguien.

La columna de estado dice cuán fuerte es la atribución:

| estado | significado |
|---|---|
| `exact` | idéntico a los valores publicados, hasta el redondeo de coma flotante |
| `3dp`, `2dp` | los valores publicados redondeados a tres o dos decimales. Los mismos datos, menos dígitos |
| `close` | consistente, pero no demostrablemente el mismo archivo. Cite con cuidado |
| `declared` | declarado por quien armó el libro, con DOI; un testimonio y no una prueba numérica |
| `communicated` | probado frente a una entrada de catálogo cuyos números vinieron de los autores por comunicación privada |
| `derived` | uno de n y k calculado a partir del otro por esta aplicación, así que el par no puede ponerse a prueba entre sí |
| `assumed` | una constante declarada, no una medición (Meo2PACZ, n = 1.8 y k = 0) |
| `unverified` | no se encontró coincidencia. La nota puede decir a qué apunta el nombre; no cite sobre esa base |

De los 685 materiales incluidos, 260 están verificados (255 exactos, cinco a dos o tres
decimales), 269 son close, 146 declarados, cinco comunicados, dos derivados y uno supuesto.
683 llevan un DOI. Los dos que no lo llevan son el aire, n = 1 y k = 0 por definición, y el
vidrio Pilkington Optiwhite, tabulado a partir de la tabla de su propia fuente. Las columnas
que no nombraban ninguna fuente se eliminaron en vez de distribuirse sin atribuir. Un
material con fuente **lleva su
nombre**: `AgC` es ahora `Ag (A. Ciesielski 2017)`. Un apilamiento nombra por tanto
sus fuentes a simple vista. Dos se establecieron con igualdad en coma flotante y no
estaban registradas en ninguna parte antes: el ITO es el conjunto de datos de
Minenkov de ITO sobre vidrio y la plata es la de Ciesielski y colaboradores.

**Los nombres viejos siguen funcionando.** Un nombre es una clave, no una etiqueta,
así que los proyectos guardados y los guiones existentes siguen resolviéndose a
través de una tabla de alias. Un libro que todavía use una grafía antigua tiene
precedencia sobre el alias, así que abrir un archivo más viejo nunca redirige en
silencio a un conjunto de datos distinto.

Una coincidencia tiene que concordar en **ambas**, n y k. Una versión anterior
clasificaba solo por el índice de refracción y atribuía `PEDOTCh` a Chen y
colaboradores; su n sí coincide con dos decimales pero su k difiere en un 24% del
rango de k, así que es otra muestra y no lleva cita.


**Las exportaciones llevan las referencias.** La cabecera de cada archivo exportado
lista las fuentes distintas de los materiales que ese apilamiento usó de verdad,
sin repetir DOI, seguida de una línea que nombra los materiales que no tienen
ninguna. Solo se escriben las atribuciones citables: verificadas, close, declaradas y comunicadas.

**La exportación BibTeX es solo por DOI**, por diseño, con la referencia en texto
libre como comentario. Partir una cadena de cita en campos BibTeX por patrones es
como una lista de referencias acaba con autores equivocados; resuelva el DOI en un
gestor de referencias en su lugar.

Un libro sin hoja Sources es normal. Cualquier cosa que monte usted mismo carecerá
de ella, y cada material que contenga se informa como no verificado en vez de
rechazarse el archivo.

---

## Base de datos de materiales

Un `.xlsx` con una columna de longitud de onda seguida de columnas emparejadas
`<Nombre>_n` y `<Nombre>_k`. La interpolación es lineal, y las longitudes de onda
fuera de rango se fijan a los valores del borde en vez de extrapolarse.

Los materiales añadidos en tiempo de ejecución (resultados de Kramers-Kronig,
absorbedores con la banda prohibida desplazada) llevan su propia malla de
longitudes de onda y se interpolan por material.

La capa frontal se trata de forma incoherente si su material es uno de los
materiales de ventana, así que nombrar los materiales es funcional, no
cosmético.

---

## Validación

Cada guion se puede ejecutar directamente e imprime lo que comprobó.

| Guion | Comprueba |
|---|---|
| `tests/validate_stack.py` | conservación de la energía; R del modelo contra una RS medida |
| `tests/validate_fit.py` | convergencia del ajuste de espesor y mejora del RMSE |
| `tests/validate_collection.py` | la cadena completa EQE → Tf → IQE → fc(0) sobre registros reales |
| `tests/validate_kk.py` | referencia de Lorentz; consistencia KK de todos los materiales |
| `tests/validate_fc.py` | todas las reducciones y límites entre las ecuaciones 15 y 25 |
| `tests/validate_back_slab.py` | lámina de salida incoherente: energía, límites, supresión de franjas |
| `tests/validate_incoherent_layers.py` | capas incoherentes dentro del apilamiento: frente al código de Kurt Taretto, promedio de fase, energía |
| `tests/validate_incoherent_gui.py` | la columna Incoh. y la IQE de la pestaña fC sin medición |
| `tests/validate_zero_bands.py` | ninguna banda de k = 0, rellenos dentro de la resolución de su fuente, calificaciones sobre valores medidos |
| `tests/validate_landscape_loss.py` | detección de degeneración del paisaje; cierre del balance de pérdidas |

La selección del rango lineal es compartida, está en `src/tmm/fitutils.py`, y
ofrece dos criterios porque los ajustes necesitan criterios distintos.

El predeterminado, que usan los ajustes de colección y de Urbach, es el **error
estándar residual**: entre las ventanas estadísticamente indistinguibles de la
mejor por una prueba F sobre el cociente de varianzas, gana la más larga. El R² no
es comparable entre ventanas de distinta extensión, así que maximizarlo significa
en silencio preferir la más ancha.

El ajuste de Tauc usa **R² en su lugar**, tomando la ventana más larga que quede
dentro de 0.001 de la mejor. El argumento de arriba no se traslada a un eje y que
abarca décadas: el error estándar residual está en las unidades de y, y (αE)² cruza
cuatro o cinco décadas sobre un borde de absorción, así que siempre prefiere un
trozo plano de cola sub-gap al propio borde. El R² es libre de escala. Necesita a
su lado la regla de longitud, ya que en una curva suave y densamente muestreada
cualquier ventana de longitud mínima puntúa un espurio 1.0000.

El argumento `search` de `best_linear_window` acota dónde puede **empezar** una
ventana, no dónde debe terminar; su longitud la acota `max_points`.

---

## Problemas conocidos de los datos

- **`FAPI_K` está rellenado por debajo de 850 nm.** Su k se mantiene en un valor
  constante de 4.367e-04 de 850 a 1000 nm en vez de seguir cayendo, así que α deja
  de cambiar ahí mientras la EQE sigue bajando. Cualquier ajuste que lea esa región
  está ajustando una constante, y el resultado de absorción débil que salga de ahí
  no significa nada. Termine el rango de análisis en 850 nm, o reemplace la
  columna. La pestaña Consistencia detecta esto y nombra la longitud de onda.
- **`PCBM2` y `PCBM` son conjuntos de datos distintos, no un cambio de nombre.** El
  libro lleva los dos, y difieren hasta en 0.053 en n y 0.019 en k. Elija uno de
  forma deliberada y registre cuál, porque un apilamiento que cambie en silencio
  entre ellos desplazará sus resultados.
- **`PCBM` y `C60` están sostenidos planos por encima de 850 nm**, la misma
  extrapolación fijada que se describe para `ITOM` más abajo. Los análisis que
  terminan en 850 nm no se ven afectados.
- **`ITOM` está sostenido plano por encima de 850 nm.** Su n se queda en 1.48019 y
  su k en 0.03606, constantes, de 851 a 1000 nm. Eso es una extrapolación fijada y
  no datos: por debajo de 851 nm la columna coincide exactamente con el conjunto de
  datos de Minenkov de ITO sobre vidrio, y ese conjunto sigue cayendo hasta
  n = 1.216 y k = 0.0713 en 1000 nm. Cualquier análisis que pase de 850 nm con una
  capa `ITOM` está usando allí constantes inventadas. Los análisis que terminan en
  850 nm no se ven afectados.
- **`ITOM` tiene el mayor residuo Kramers-Kronig entre los no metales** y no está
  concentrado en los bordes de la ventana. Parte de esto es la cola plana de
  arriba. El resto puede ser truncamiento genuino, ya que la absorción por
  portadores libres del ITO se extiende bastante más allá de 1000 nm y su
  contribución de Drude a n es ancha, pero vale la pena comprobarlo contra datos
  n,k que lleguen más allá del borde de plasma.
- **Ningún ITO publicado en este libro describe un electrodo comercial de ITO sobre
  vidrio entre 330 y 400 nm.** La reflectancia de superficie frontal medida de una
  película así tiene su máximo en el 11.7% cerca de 370 nm; todos los conjuntos de
  datos incluidos predicen del 21 al 23% a la misma longitud de onda y el mismo
  espesor. La discrepancia está en n, no en k, ya que la transmitancia concuerda
  dentro de unos pocos pp mientras que la reflectancia está sesgada en +10.5 pp.
  Use la sección 5.1 para ajustar el electrodo que está de verdad en el
  dispositivo. Esta banda es donde se concentran los puntos de EQE imposibles
  cuando llegan a aparecer.
