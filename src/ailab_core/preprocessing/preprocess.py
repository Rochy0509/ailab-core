import pandas as pd
import numpy as np

def parse_robot_data(file_path):
  """
  Function to parse the robot execution failures dataset by iterating through and using the tab spaces
  as split method to rearrange the dataset into columns and move target to last column.
  """
  lines = [line.strip() for line in open(file_path) if line.strip()]
  data = [[*sum([lines[i*16 + j].split('\t') for j in range(1, 16)], []), lines[i*16]]
          for i in range(len(lines)//16)]
  return pd.DataFrame(data, columns=[f"{p}{i}" for i in range(1,16) for p in ["fx","fy","fz","tx","ty","tz"]] + ["target"])

def load_datasets(names, file_path):
  """
  Function that parse all datasets d by iterating through a file_path lists,
  it use a match subject style (switch case in python) to determine what action to take
  if a csv or data extension is given.
  """
  datasets = {}
  for i in range(len(file_path)):
    file_extension = file_path[i].split('.')[-1].lower()

    match subject := file_extension:
        case "csv":
          datasets[names[i]] = pd.read_csv(file_path[i])
        case "data":
          datasets[names[i]] = parse_robot_data(file_path[i])
        case _:
          raise ValueError(f'Unknow file, please check file_path: {file_path[i]}')
  return datasets   
   
def clean_dataset(df, column_remove=None):
  """
  Function to clean dataset, with optional remove of column. It drops any NaN value
  """
  df_cleaned = df.dropna()
  df_cleaned = df.dropna(axis=1)
  while True:
    if column_remove in df_cleaned.columns:
      df_cleaned = df_cleaned.drop(column_remove, axis=1)
    else:
      break
  return df_cleaned

def arrange_target(df, target_name):
  """
  Function to move target variable to last column
  """ 
  col = df.pop(target_name)
  df.insert(len(df.columns), target_name, col)
  return df

def split_dataset(df, target_name, train_size=0.8, random_state=42):
    """
    Function to split dataset, it does remove the target variable from features and split them
    by default it has a train_size of 0.8 (80%) but can accept another size, also takes input of 
    random_state to shuffle the dataset for increment randomness in the split and avoid bias.
    """
    features = df.columns.tolist()
    features.remove(target_name)

    df_data = df[features + [target_name]].copy()

    shuffle_df = df_data.sample(frac = 1, random_state=random_state).reset_index(drop=True)

    train_sz = int(train_size * len(df_data))
    train_set = shuffle_df[:train_sz]
    test_set = shuffle_df[train_sz:]

    X_train = train_set[features]
    y_train = train_set[target_name]
    X_test = test_set[features]
    y_test = test_set[target_name]

    return X_train, y_train, X_test, y_test

def normalize_features(X_train, X_test=None):
    X_train = np.asarray(X_train, dtype=float)
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1

    X_train_norm = (X_train - mean) / std

    if X_test is not None:
        X_test = np.asarray(X_test, dtype=float)
        X_test_norm = (X_test - mean) / std
        return X_train_norm, X_test_norm, mean, std
    else:
        return X_train_norm, mean, std