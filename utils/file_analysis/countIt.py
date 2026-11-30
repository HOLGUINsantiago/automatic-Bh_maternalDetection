import os
import pandas as pd

# Ruta base
base_dir = r'G:\LBN\Maternal_auto_classification_train_deepethogram\DATA'

# Inicializar contadores por grupo
counts_cont = None
counts_lbn = None

videos_cont = 0
videos_lbn = 0
# Recorrer archivos
for root, _, files in os.walk(base_dir):
    for file in files:
        if file.endswith('_labels.csv'):
            file_path = os.path.join(root, file)
            df = pd.read_csv(file_path)

            # Quitar columnas de índice exportadas por pandas (por ejemplo 'Unnamed: 0').
            unnamed_cols = [c for c in df.columns if str(c).startswith('Unnamed')]
            if unnamed_cols:
                df = df.drop(columns=unnamed_cols)

            # Sumar los valores por columna
            counts = df.sum()

            # Clasificar por tipo
            if 'CONT' in file:
                videos_cont += 1 
                if counts_cont is None:
                    counts_cont = counts
                else:
                    counts_cont += counts
            elif 'LBN' in file:
                videos_lbn += 1
                if counts_lbn is None:
                    counts_lbn = counts
                else:
                    counts_lbn += counts

# Mostrar resultados
print("\nTotal de frames por comportamiento en archivos CONT:")
print(counts_cont.astype(int))

print("\nTotal de frames por comportamiento en archivos LBN:")
print(counts_lbn.astype(int))


print("\nvideos CONT:")
print(videos_cont)

print("\nvideos LBN:")
print(videos_lbn)