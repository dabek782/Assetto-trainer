# 🏎️ Wirtualny inżynier wyścigowy — analiza telemetrii Assetto Corsa (Monza)

Projekt zaliczeniowy z przedmiotu **Programowanie zaawansowane**.

Kompleksowy system zbierania telemetrii na żywo z symulatora **Assetto Corsa** (samochód **Ferrari 488 GT3**, tor **Monza**, stały setup), czyszczenia i normalizacji przestrzennej danych w `pandas`, automatycznej detekcji zakrętów, modelowania czasów okrążeń i sektorów w `scikit-learn` oraz interaktywnej diagnostyki błędów kierowcy w **Streamlit**.

---

## Architektura i etapy projektu

1. **Logger telemetrii czasu rzeczywistego (`src/data/raw/rawData.py`)**
   - Niskopoziomowy odczyt pamięci współdzielonej Windows (`mmap` + `ctypes`, wyrównanie struktur `_pack_ = 4`, bufory `Local\acpmf_physics` oraz `Local\acpmf_graphics`) z częstotliwością `~60 Hz`.
   - Deduplikacja ramek po `packetId`, filtrowanie aktywnej jazdy po torze (`status == 2`, `isInPit == 0`) i automatyczny zrzut telemetrii do formatu `.parquet`.
   - Zebrany zbiór: **4 sesje jazdy** (54 pełne okrążenia, z czego **32 w 100% czyste okrążenia** w przedziale `113.577 s` – `120.618 s`).

2. **Czyszczenie i normalizacja przestrzenna (`src/clean/cleanData.ipynb`)**
   - Usunięcie okrążeń wyjazdowych, wyjazdów poza tor (`numberOfTyresOut > 2`), spinów (`speedKmh <= 20`) oraz jednoklatkowych artefaktów timera na linii start–meta.
   - Zamiana osi czasu na oś pozycji na torze: podział `normalizedCarPosition` (`0.0–1.0`) na **1000 równych segmentów przestrzennych** (`track_segment` `0..999`, ok. `5.8 m` każdy) i agregacja kanałów telemetrii do zbioru `clean_telemetry.parquet` (`32 000 wierszy × 16 kolumn`).

3. **Analiza wizualna i automatyczna detekcja zakrętów (`src/data/processed/analisys.ipynb`)**
   - Wizualizacja profili prędkości, rozkładu czasów okrążeń, wykresu **delty czasu** (`+7.04 s` między najwolniejszym a najszybszym czystym okrążeniem) oraz mapy GPS toru Monza pokolorowanej przedziałami prędkości.
   - **Automatyczny detektor zakrętów:** wyznaczenie wszystkich **7 stref zakrętów Monzy** (`Rettifilo`, `Curva Grande`, `Roggia`, `Lesmo 1`, `Lesmo 2`, `Ascari`, `Parabolica`) bezpośrednio z uśrednionego profilu przeciążenia bocznego (`|accG_x| > 0.75 G`) i hamowania (`brake > 0.1`) wygładzonego oknem kroczącym `.rolling()`.

4. **Modele uczenia maszynowego (`src/ml/ml.ipynb`)**
   - **Etap globalny (1 model na całe okrążenie, 25 cech):** zestawienie klasycznych modeli liniowych, drzewiastych (`RandomForest`, `GradientBoosting`), modeli z regularyzacją (`LassoCV`, `ElasticNetCV`, `PLSRegression`, `HuberRegressor`, `VotingRegressor`) oraz systemu **`mljar-supervised` (`AutoML`)**. Wykazano, że przy małej próbce (`N = 32`) rozbudowane zespoły drzew i AutoML silnie przeuczają się na zbiorze treningowym i przegrywają z dobrze dobraną regularyzacją.
   - **Etap sektorowy (7 osobnych modeli `RidgeCV` ze `StandardScaler`):** rozbicie predykcji na 7 wykrytych sektorów toru i dodanie cech wynikających z fizyki ruchu (m.in. odwrotność prędkości `1 / speed` z relacji $t = s / v$, `entry_speed`, `exit_speed`, płynność pracy kierownicą `std_steer`, szczytowe i średnie `|accG_x|`), co pozwoliło trzykrotnie obniżyć błąd predykcji okrążenia.

5. **Wirtualny Inżynier i Dashboard (`src/ml/enginner.ipynb`, `src/app.py`)**
   - Eksport wytrenowanych modeli sektorowych i macierzy cech do `sector_engineer.joblib`.
   - Interaktywna aplikacja w **Streamlit** porównująca wybrane okrążenie kierowcy z rekordem toru (`113.577 s`): kafelki KPI, wykres strat i zysków czasowych w 7 sektorach, tabela diagnostyczna parametrów przejazdu w najgorszym zakręcie oraz mapa prędkości wybranego okrążenia.

Szczegółowy opis prac: [PLAN.md](PLAN.md)

---

## Podsumowanie wyników modeli ML

| Podejście / Model | Walidacja 5-fold `CV MAE` | Zbiór testowy `MAE` | Zbiór testowy `R²` | Wnioski |
| :--- | :---: | :---: | :---: | :--- |
| `LinearRegression` (globalny) | `2.591 s` | `1.043 s` | `0.676` | Silne przeuczenie przez współliniowość 25 cech |
| `AutoML` (`mljar-supervised`, *Compete*) | — | `1.622 s` | `0.402` | Przeuczenie dużego zespołu modeli na małej próbce |
| `RandomForestRegressor` (globalny) | `0.883 s` | `1.562 s` | `0.443` | Słaba ekstrapolacja skrajnie szybkich/wolnych okrążeń |
| `ElasticNetCV` (globalny, L1 + L2) | `0.654 s` | `0.943 s` | `0.778` | Stabilne wagi zgodne z fizyką jazdy |
| `VotingRegressor` (`Huber` + `RidgeCV`, globalny) | `0.608 s` | `0.957 s` | `0.763` | Najlepszy model globalny (5 zakrętów) |
| **`7× RidgeCV` (modele sektorowe + cechy fizyczne)** | **`0.234 s`** | **`0.284 s`** | **`0.983`** | **Uwzględnienie *Curva Grande* i relacji $1/v$** |

---

## Struktura repozytorium

```text
├── src/
│   ├── data/
│   │   ├── raw/
│   │   │   ├── rawData.py           # Logger pamięci współdzielonej Assetto Corsa -> Parquet
│   │   │   └── converter.py         # Skrypt pomocniczy konwersji CSV -> Parquet
│   │   └── processed/
│   │       └── analisys.ipynb       # EDA, wykresy telemetrii i automatyczna detekcja zakrętów
│   ├── clean/
│   │   └── cleanData.ipynb          # Filtracja anomalii i normalizacja do 1000 segmentów
│   ├── ml/
│   │   ├── ml.ipynb                 # Modele globalne, AutoML i 7 modeli sektorowych
│   │   └── enginner.ipynb           # Prototyp diagnostyki sektorowej Wirtualnego Inżyniera
│   └── app.py                       # Interaktywny dashboard w Streamlit
├── PLAN.md                          # Szczegółowy plan i dokumentacja etapów projektu
├── requirements.txt                 # Lista zależności Pythona
└── README.md
```

---

## Technologie

* **Język:** Python 3.13
* **Akwizycja i dane:** `mmap`, `ctypes`, `pandas`, `numpy`, `pyarrow` / `fastparquet`
* **Wizualizacja i UI:** `matplotlib`, `seaborn`, `streamlit`
* **Uczenie maszynowe:** `scikit-learn`, `mljar-supervised`, `joblib`
* **Jakość kodu i środowisko:** `ruff`, Jupyter Notebook

---

## Uruchomienie

### 1. Instalacja środowiska

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Uruchomienie dashboardu Wirtualnego Inżyniera (Streamlit)

*(Wymaga wygenerowanych wcześniej plików `src/data/processed/clean_telemetry.parquet` oraz `src/ml/sector_engineer.joblib` z notebooków).*

```powershell
.\env\Scripts\streamlit run src/app.py
```

### 3. Zbieranie nowej telemetrii z gry Assetto Corsa

Uruchom Assetto Corsę (tor Monza, sesja na torze), a następnie w terminalu:

```powershell
.\env\Scripts\python src/data/raw/rawData.py
```
