import pandas as pd

df = pd.read_csv('../data/uma_sex_data.csv')

patch_data = {
    'アグネスデジタル': 'Male',
    'アドマイヤベガ': 'Male',
    'エアメサイア': 'Female',
    'エイシンフラッシュ': 'Male',
    'エスポワールシチー': 'Male',
    'エルコンドルパサー': 'Male',
    'オグリキャップ': 'Male',
    'オルフェーヴル': 'Male',
    'カルストンライトオ': 'Male',
    'キタサンブラック': 'Male',
    'ゴールドシチー': 'Male',
    'サウンズオブアース': 'Male',
    'サクラローレル': 'Male',
    'サトノクラウン': 'Male',
    'シンボリルドルフ': 'Male',
    'タイキシャトル': 'Male',
    'ダンツフレーム': 'Male',
    'ツルマルツヨシ': 'Male',
    'トウカイテイオー': 'Male',
    'トランセンド': 'Male',
    'トーセンジョーダン': 'Male',
    'ナリタブライアン': 'Male',
    'ハルウララ': 'Female',
    'フリオーソ': 'Male',
    'マチカネタンホイザ': 'Male',
    'マチカネフクキタル': 'Male',
    'メジロアルダン': 'Male',
    'メジロドーベル': 'Female',
    'ライスシャワー': 'Male',
    'ワンダーアキュート': 'Male'
}

for name, sex in patch_data.items():
    df.loc[df['Name'] == name, 'Sex'] = sex

df.to_csv('../data/uma_sex_data.csv', index=False)
print("Patched uma_sex_data.csv")
print(df['Sex'].value_counts())
