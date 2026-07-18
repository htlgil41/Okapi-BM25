# Motor de Búsqueda Léxica: Implementación de Okapi BM25 en Go

Este repositorio contiene una implementación desde cero, optimizada y concurrente del algoritmo de recuperación de información **Okapi BM25** (Best Matching 25) utilizando el lenguaje de programación Go. 

El sistema está diseñado para procesar textos masivos (como libros o manuales) mediante técnicas de segmentación (*chunking*) y procesamiento paralelo nativo con *Goroutines*.

---

## 🚀 Arquitectura Teórica: ¿Cómo funciona BM25?

Okapi BM25 evalúa la relevancia de un documento $D$ frente a una consulta $Q$ (compuesta por los términos $q_1, q_2, \dots, q_n$) mediante la siguiente ecuación matemática:

$$\text{Score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

### Componentes Críticos (El porqué de la matemática)

1. **IDF (Inverse Document Frequency - Rareza Global):**
   $$\text{IDF}(q_i) = \ln \left( 1 + \frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} \right)$$
   * **Propósito:** Mide qué tan común o extraño es un término en todo el sistema. Si una palabra aparece en casi todos los documentos (ej. "el", "de"), su IDF tiende a **cero**. Si es una palabra clave rara (ej. "Golang", "Raft"), su IDF es **alto**.
   * **Ajuste Técnico:** El `+ 1` dentro del logaritmo previene puntuaciones negativas, asegurando que las palabras ultra-comunes no resten relevancia.

2. **TF (Term Frequency) y Saturación ($k_1$):**
   * **Propósito:** Mide cuántas veces aparece el término dentro del documento evaluado ($f(q_i, D)$).
   * **El factor $k_1$ (Por defecto `1.2`):** Controla la saturación. A diferencia de TF-IDF clásico, donde más repeticiones aumentan el puntaje indefinidamente, BM25 frena este crecimiento. Un documento con 50 menciones de una palabra obtendrá un puntaje casi idéntico a uno con 5 menciones, bloqueando el *keyword spamming*.

3. **Normalización de Longitud ($b$):**
   * **Propósito:** Compara la longitud del documento actual ($|D|$) contra la longitud promedio de todos los documentos ($\text{avgdl}$).
   * **El factor $b$ (Por defecto `0.75`):** Penaliza a los documentos excesivamente largos. Un texto gigante tiene más probabilidades de contener una palabra por puro azar estadístico. Si $b = 1$, la penalización por longitud es severa; si $b = 0$, se ignora por completo.

---

## 📦 Explicación Detallada del Código (Estructura por Estructura)

### 1. La Memoria Central (`BM25`)
Esta estructura guarda los estados numéricos calculados del corpus. No almacena el texto plano original, optimizando el uso de la memoria RAM.

```go
type BM25 struct {
	DocCount     int                // N: Número total de fragmentos indexados.
	AvgDocLen    float64            // avgdl: Longitud promedio de los fragmentos en palabras.
	DocLens      []int              // |D|: Un array donde el índice mapea a la longitud de ese bloque.
	DocTermFreqs []map[string]int   // TF: Tabla hash local por documento para saber cuántas veces se repite cada término.
	DocFreqs     map[string]int     // DF: Tabla hash global. Cuenta en cuántos documentos aparece un término (crucial para IDF).
	K1           float64            // Parámetro de saturación (1.2)
	B            float64            // Parámetro de longitud (0.75)
}
```

### 2. Segmentación de Datos (`CrearChunks`)
El algoritmo BM25 decae si el corpus es de un solo documento ($N=1$). Por ello, esta función fragmenta un único texto largo en bloques de palabras fijos de manera secuencial. 

Al modelo de **Bolsa de Palabras** (*Bag of Words*) no le importa si una frase se corta gramaticalmente a la mitad; la matemática procesa los términos de forma atómica e independiente.

```go
func CrearChunks(textoLargo string, palabrasPorChunk int) []Chunk {
	palabras := strings.Fields(textoLargo)
	var chunks []Chunk
	var fragmentoActual []string
	chunkID := 1

	for _, palabra := range palabras {
		fragmentoActual = append(fragmentoActual, palabra)
		
		if len(fragmentoActual) >= palabrasPorChunk {
			chunks = append(chunks, Chunk{
				ID:    chunkID,
				Texto: strings.Join(fragmentoActual, " "),
			})
			chunkID++
			fragmentoActual = nil 
		}
	}
	// Resguardo para palabras remanentes
	if len(fragmentoActual) > 0 {
		chunks = append(chunks, Chunk{ID: chunkID, Texto: strings.Join(fragmentoActual, " ")})
	}
	return chunks
}
```

### 3. Constructor Concurrente (`NewBM25Concurrente`)
Para acelerar la indexación en CPUs multinúcleo, se lanza una *Goroutine* por cada fragmento de texto. 

* **`strings.Fields(strings.ToLower(...))`**: Normaliza el texto convirtiéndolo a minúsculas y removiendo espacios, garantizando que "Algoritmo" y "algoritmo" se computen como el mismo token.
* **`sync.Mutex`**: Debido a que múltiples hilos intentan escribir simultáneamente en el mapa global de frecuencias `DocFreqs` y modificar `totalLen`, el Mutex bloquea temporalmente la memoria para evitar una condición de carrera (*race condition*).

```go
func NewBM25Concurrente(chunks []Chunk) *BM25 {
	n := len(chunks)
	docLens := make([]int, n)
	docTermFreqs := make([]map[string]int, n)
	docFreqs := make(map[string]int)
	totalLen := 0

	var mu sync.Mutex
	var wg sync.WaitGroup

	for i, chunk := range chunks {
		wg.Add(1)
		go func(idx int, c Chunk) {
			defer wg.Done()
			words := strings.Fields(strings.ToLower(c.Texto))
			docLens[idx] = len(words)
			
			termFreq := make(map[string]int)
			for _, word := range words {
				termFreq[word]++
			}
			docTermFreqs[idx] = termFreq

			mu.Lock()
			totalLen += len(words)
			for word := range termFreq {
				docFreqs[word]++
			}
			mu.Unlock()
		}(i, chunk)
	}
	wg.Wait() // Sincronización: Espera el fin de todas las rutinas antes de calcular promedios

	return &BM25{
		DocCount: n, AvgDocLen: float64(totalLen) / float64(n),
		DocLens: docLens, DocTermFreqs: docTermFreqs, DocFreqs: docFreqs,
		K1: 1.2, B: 0.75,
	}
}
```

### 4. Función de Puntuación (`Score`)
Es la ejecución de la consulta. Procesa cada palabra de la búsqueda del usuario y acumula su peso en el documento objetivo.

* **`if tf == 0 { continue }`**: Si la palabra clave de la consulta no existe en el fragmento analizado, se salta inmediatamente de iteración mediante `continue`. Esto ahorra ciclos de cómputo pesados al omitir operaciones aritméticas flotantes innecesarias.

```go
func (bm *BM25) Score(query string, docIdx int) float64 {
	queryTerms := strings.Fields(strings.ToLower(query))
	score := 0.0
	docLen := float64(bm.DocLens[docIdx])

	for _, term := range queryTerms {
		tf := float64(bm.DocTermFreqs[docIdx][term])
		if tf == 0 {
			continue 
		}

		idf := bm.IDF(term)
		numerator := tf * (bm.K1 + 1)
		denominator := tf + bm.K1*(1.0-bm.B+bm.B*(docLen/bm.AvgDocLen))
		
		score += idf * (numerator / denominator)
	}
	return score
}
```

---

## 📊 Ventajas de este enfoque
* **Híper-focalizado:** Al dividir textos largos en fragmentos (*chunks*), el buscador no solo indica si el término existe en el archivo, sino que apunta directamente al **Bloque ID** específico donde se localiza la coincidencia.
* **Matemática Inalterada:** Al modelo matemático no le afecta la degradación de la sintaxis gramatical provocada por los cortes arbitrarios de los bloques de texto; la distribución estadística se preserva de forma consistente.

## 🎯 Casos de Uso y Necesidades del Mundo Real

El algoritmo Okapi BM25 implementado mediante fragmentación (*chunking*) y procesamiento concurrente resuelve problemas específicos donde las bases de datos tradicionales (como búsquedas por `LIKE %texto%` en SQL) o los modelos de Inteligencia Artificial (Embeddings/LLMs) no son eficientes, son lentos o resultan muy costosos.

### 1. Casos de Aplicación Práctica

*   **Sistemas de Preguntas Frecuentes (FAQ) Internos:** Buscar de forma instantánea respuestas precisas dentro de manuales de usuario, políticas de empresa o guías de soporte técnico corporativas que miden cientos de páginas.
*   **Buscadores de Código Fuente y Repositorios:** Localizar funciones, variables o comentarios específicos dentro de bases de código gigantescas en proyectos de software, donde la coincidencia exacta de la palabra clave es más crítica que el contexto semántico.
*   **Pre-filtrado para Arquitecturas RAG (Retrieval-Augmented Generation):** Servir como el primer filtro ultra-rápido en sistemas de IA. En lugar de enviar un libro entero a un LLM (lo cual es costoso y excede los límites de contexto), BM25 encuentra los 3 fragmentos más relevantes en microsegundos y solo esos fragmentos se envían a la IA.
*   **Análisis de Registros de Sistema (Log Auditing):** Rastrear errores o advertencias específicas dentro de archivos de *logs* de servidores de producción de varios gigabytes, dividiendo el historial por bloques de tiempo o líneas de ejecución.
*   **Motores de Búsqueda de Comercio Electrónico (E-commerce):** Clasificar productos de un catálogo por relevancia en base a la coincidencia exacta de los términos que el cliente escribe en la barra de búsqueda, penalizando descripciones sospechosamente largas o repetitivas.

### 2. ¿Qué Necesidades Técnicas Resuelve este Algoritmo?

*   **Evita el "Keyword Spamming" (Saturación Maliciosa):** Si un documento repite fraudulentamente la palabra "descuento" 500 veces para engañar al sistema, el parámetro $k_1$ de BM25 satura la puntuación. Un documento legítimo que use la palabra 4 veces de forma natural competirá en igualdad de condiciones.
*   **Neutraliza la Desventaja de Textos Largos:** Un libro de leyes de 2,000 páginas siempre tendrá más palabras compartidas con una consulta que un decreto de 2 páginas por pura probabilidad. El parámetro $b$ de BM25 escala y normaliza la longitud, protegiendo a los documentos cortos y concisos.
*   **Independencia de Infraestructura Compleja:** No requiere levantar servidores pesados de bases de datos vectoriales (como Pinecone o Milvus) ni pagar servicios externos de Inteligencia Artificial. Todo el motor corre en la memoria RAM nativa de tu aplicación en Go de manera ultra-ligera.
*   **Cero Costo de Procesamiento por GPU:** Al ser un algoritmo puramente estadístico y matemático tradicional, se ejecuta al 100% en la CPU. El uso de las *Goroutines* permite exprimir el hardware multinúcleo al máximo durante la fase de indexación masiva.


### 3. Casos de Aplicación Avanzados por Industria

#### 🔍 LegalTech y Auditoría de Contratos
*   **Búsqueda de Cláusulas Específicas:** Buscar términos de cumplimiento o penalizaciones dentro de miles de contratos de cientos de páginas. BM25 localiza de forma exacta el fragmento o artículo legal que contiene la combinación de términos jurídicos, ignorando la estructura repetitiva del lenguaje legal (*"por cuanto"*, *"en fe de lo cual"*).

#### 🏥 Salud e Historiales Clínicos
*   **Análisis de Reportes Médicos:** Filtrar y clasificar reportes de pacientes basados en síntomas o diagnósticos específicos anotados por médicos en texto libre. Al dividir los historiales por consultas (chunks), BM25 destaca los fragmentos donde aparecen combinaciones raras de síntomas (ej. *"síndrome de Guillain-Barré"*), ignorando términos clínicos comunes (*"paciente"*, *"presenta"*, *"dolor"*).

#### 🎮 Videojuegos y Gestión de Lore / Diálogos
*   **Buscadores en Wikis de Juegos y Guiones:** En juegos de rol (RPGs) con millones de líneas de diálogo o wikis masivas de historia, el motor localiza qué personaje o qué sección del mapa habla sobre un objeto, misión o evento específico del mundo virtual, permitiendo a los desarrolladores auditar la consistencia de la narrativa.

#### 📈 Finanzas y Análisis de Reportes Trimestrales
*   **Minería de Reportes de Ganancias (Earnings Calls):** Analizar las transcripciones de las conferencias financieras de las empresas que cotizan en bolsa. Al buscar conceptos como *"riesgo inflacionario"* o *"cuello de botella en cadena de suministro"*, BM25 extrae los párrafos exactos donde los directivos discuten estos problemas, acelerando la toma de decisiones de los analistas de inversión.

#### 🛡️ Ciberseguridad y Threat Intelligence
*   **Análisis de Reportes de Vulnerabilidades:** Buscar indicadores de compromiso (IoCs), nombres de malware o técnicas de ataque dentro de repositorios masivos de reportes de seguridad en texto plano (como los de MITRE ATT&CK o bases de datos de CVEs). El algoritmo posiciona al principio los bloques técnicos que describen la mecánica exacta de la vulnerabilidad buscada.

#### 🎓 Educación y Plataformas de E-Learning
*   **Buscador Atómico en Libros de Texto:** En plataformas educativas con bibliotecas digitales gigantescas, permite a los estudiantes buscar un concepto (ej. *"mitosis celular"* o *"termodinámica de gases"*) y saltar directamente al bloque de texto de 100 palabras exacto dentro del libro de 800 páginas donde se explica dicho concepto.
