import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

titanic = sns.load_dataset("titanic") # 타이타닉 불러오기
titanic.to_csv("titanic.csv", index=False)
print(titanic.head())
print(titanic.info())
print(titanic.isnull().sum()) # 각 열별 결측치 확인

titanic["age"] = titanic["age"].fillna(titanic["age"].median())
# age 열 결측치를 전체 나이의 중앙값으로 채우기

#embarked의 결측치 2개와 embark_town의 결측치 2개를 채우기
print(titanic["embarked"].value_counts())
titanic["embarked"] = titanic["embarked"].fillna("S")
titanic["embark_town"] = titanic["embark_town"].fillna("Southampton")

# deck의 결측치 688개를 C 로 채우기
print(titanic["deck"].value_counts())
titanic["deck"] = titanic["deck"].fillna("C")

print(titanic.isnull().sum()) # 각 열별 결측치 확인

print(titanic.survived.value_counts())

#  시각화 분석

# 성별 생존자수 분석
f, ax = plt.subplots(1, 2, figsize=(10,5)) # 한줄에 두 개의 차트그리기, 크기설정


titanic["survived"][titanic["sex"] == "male"].value_counts().sort_index().plot.pie(
    explode=[0,0.1], autopct="%1.1f%%", ax=ax[0], shadow=True,)
titanic["survived"][titanic["sex"] == "female"].value_counts().sort_index().plot.pie(
    explode=[0,0.1], autopct="%1.1f%%", ax=ax[1], shadow=True,)

ax[0].set_title("MALE")
ax[1].set_title("FEMALE")

plt.show()

# 객실 등급별 생존자 수 그래프
sns.countplot(x="pclass",hue="survived", data=titanic)

plt.title("PClass vs Survived")
plt.show()

# 상관분석
titanic_corr = titanic.corr(method="pearson", numeric_only=True) # 피어슨 상관계수
print(titanic_corr)

titanic_corr.to_csv("titanic_corr.csv", index=False)

sns.pairplot(titanic, hue="survived")
plt.show()

sns.catplot(x = "pclass", y = "survived", hue = "sex", data=titanic, kind="point")
plt.show()

# 나이를 등급으로 나누는 함수 -> 0~7 등급 (ex) 1~10살->0, 11~20->1,..70세 이상 7등
def category_age(age):
    if age<10: # 10세 미만
        return 0
    elif age<20: # 10대
        return 1
    elif age<30: # 20대
        return 2
    elif age<40: # 30대
        return 3
    elif age<50: # 40대
        return 4
    elif age<60: # 50대
        return 5
    elif age<70: # 60대
        return 6
    else: # 70세 이상
        return 7

titanic["age2"] = titanic["age"].apply(category_age)
# titanic 데이터에 age2라는 새로운 열을 생성
# ->기존의 age 열의 값들을 category_age 함수에 넣어서 등급으로 환산
titanic["sex"] = titanic["sex"].map({"male":1, "female":0})
# 성별 male->1, female->0으로 변환
titanic["family"] = titanic["sibsp"] + titanic["parch"] + 1
# 형제, 자매, 배우자 + 부모, 자식 + 본인 1
print(titanic.head())

heatmap_data = titanic[['survived','sex','age2','family','pclass','fare']]

print(heatmap_data.corr())

colormap = plt.cm.RdBu

sns.heatmap(heatmap_data.corr(), annot=True, cmap=colormap, vmin=0, vmax=1,
linecolor="white", square=True, linewidths=0.1, annot_kws={"size":10})
plt.show()



