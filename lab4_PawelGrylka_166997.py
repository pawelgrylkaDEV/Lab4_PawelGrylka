import pandas as pd
import numpy as np
from pymcdm.methods import TOPSIS, SPOTIS, VIKOR
from pymcdm.weights import entropy_weights
from pymcdm.helpers import rankdata
from pymcdm.correlations import weighted_spearman


filename = 'used_cars_UK.csv'

try:
    df = pd.read_csv(filename)
    print(f"Pomyślnie wczytano plik. Całkowita liczba wierszy: {len(df)}")
except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku '{filename}'.")
    exit()




if 'title' in df.columns and 'Registration_Year' in df.columns:
    df['Nazwa'] = df['title'] + " (" + df['Registration_Year'].astype(str) + ")"
else:
    df['Nazwa'] = df.index.astype(str) + "_Auto"


if 'Engine' in df.columns:
    df['Engine_Clean'] = df['Engine'].astype(str).str.replace('L', '', regex=False)
    df['Engine_Clean'] = pd.to_numeric(df['Engine_Clean'], errors='coerce')


kryteria_cols = ['Price', 'Mileage(miles)', 'Registration_Year', 'Previous Owners', 'Engine_Clean']


df_mcdm = df.dropna(subset=kryteria_cols).reset_index(drop=True)




matrix = df_mcdm[kryteria_cols].to_numpy()
alternatives = df_mcdm['Nazwa'].tolist()

print("-" * 50)
print(f"Liczba aut zakwalifikowanych do analizy (bez pustych danych): {len(alternatives)}")
print("Rozpoczynam obliczenia MCDM...")


types = np.array([-1, -1, 1, -1, 1])


matrix = matrix + 1e-9
weights = entropy_weights(matrix)

print("\n--- Wagi kryteriów (Metoda Entropii) ---")
for nazwa, waga in zip(kryteria_cols, weights):
    print(f"{nazwa:20s}: {waga:.4f}")




topsis = TOPSIS()
pref_topsis = topsis(matrix, weights, types)
rank_topsis = rankdata(pref_topsis, reverse=True)


bounds = np.vstack((np.min(matrix, axis=0), np.max(matrix, axis=0))).T
spotis = SPOTIS(bounds)
pref_spotis = spotis(matrix, weights, types)
rank_spotis = rankdata(pref_spotis, reverse=False)


vikor = VIKOR()
pref_vikor = vikor(matrix, weights, types)
rank_vikor = rankdata(pref_vikor, reverse=False)



results = pd.DataFrame({
    'Model': alternatives,
    'Cena': df_mcdm['Price'],
    'Przebieg': df_mcdm['Mileage(miles)'],
    'TOPSIS Rank': rank_topsis,
    'SPOTIS Rank': rank_spotis,
    'VIKOR Rank': rank_vikor,
    'TOPSIS Score': pref_topsis.round(4) # Wartość punktowa
})


results = results.sort_values(by='TOPSIS Rank')


print("\n--- TOP 20 NAJLEPSZYCH SAMOCHODÓW (wg TOPSIS) ---")
print(results.head(20).to_string(index=False))




corr = weighted_spearman(rank_topsis, rank_spotis)
print(f"Zgodność rankingów TOPSIS i SPOTIS: {corr:.4f}")