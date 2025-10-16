# **datasett Analysis Lab 1**
### Author: Kenneth Martinez - 100802594

import pandas as pd
from pandas.plotting import table
import matplotlib.pyplot as plt
import textwrap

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

def split_datasett(df, target_name, train_size=0.8, random_state=42):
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

def visualizer(df):
   """
   Function to help to visualize dataset, by passing a dictionary key the function use matplotlib
   to create a window that shows the dataset structure and validate their order.
   """
   n_cols = len(df.columns)
   figsize = (max(10, n_cols * 0.8), max(6, 4 * 1.2))

   fig, ax = plt.subplots(figsize = figsize)
   ax.axis('tight')
   ax.axis('off')
   tb = table(ax, df.head(), loc='center', cellLoc='center')
   tb.auto_set_font_size(False)
   tb.set_fontsize(8)
   tb.scale(1.2, 1.2) 

   for i in range(len(df.columns)):
        col_name = str(df.columns[i])
        if len(col_name) > 15:
            wrapped_text = textwrap.fill(col_name, width=8)
            tb[(0, i)].get_text().set_text(wrapped_text)

   plt.title("Visualization of Dataset", fontsize=12, fontweight='bold', pad=20)
   fig.text(0.5, 0.02, f'Shape: {df.shape} | Showing first {len(df.head())} rows', 
             ha='center', fontsize=10, style='italic')
   plt.tight_layout()
   plt.show()

#List with all path to iterate
file_path = ['dataset/breast_cancer/data.csv', 'dataset/mushroom/mushrooms.csv', 'dataset/letter_recognition/letter_recognition.csv', 
             'dataset/robot_execution_failures/lp1.data', 'dataset/robot_execution_failures/lp2.data', 'dataset/robot_execution_failures/lp3.data',
             'dataset/robot_execution_failures/lp4.data', 'dataset/robot_execution_failures/lp5.data', 'dataset/churn_modelling/Churn_Modelling.csv']

#List with names to give to each dataset after processed
names = ['cancer', 'mushroom', 'letterR', 'lp1', 'lp2', 'lp3', 'lp4', 'lp5', 'churn']
#List for identifying the target names to rearrange and when using split method
target_names = ["diagnosis", "class", "letter", "target", "target", "target", "target", "target"]

#Dictionaries for datasets without/with split
datasets = {}
split_datasets = {}

#Load dataset
loaded_datasets = load_datasets(names, file_path)

#iterating through datasets and saving their key into dictionaries.
for name, df, target_name in zip(names, loaded_datasets.values(),  target_names):
    if name == 'cancer':
       df_cleaned = clean_dataset(df, column_remove='id')
    else:
       df_cleaned = clean_dataset(df)

    df_arranged = arrange_target(df_cleaned, target_name)

    datasets[name] = df_arranged

    X_train, y_train, X_test, y_test = split_datasett(df_arranged, target_name)

    split_datasets[f'X_train_{name}'] = X_train
    split_datasets[f'y_train_{name}'] = y_train
    split_datasets[f'X_test_{name}'] = X_test
    split_datasets[f'y_test_{name}'] = y_test

#to check if data is well organize use this method, just change the key names to visualize each
visualizer(datasets.get('lp1')) # datasets.get('key_name') shows datasets before split method
visualizer(split_datasets.get('Xtrain_cancer')) # split_datasets.get("key_name") shows the split sets into train and test
