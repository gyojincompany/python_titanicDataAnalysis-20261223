import pandas as pd

data = {
    "study_time":[1,2,3,4,5,6],
    "score":[50,60,70,80,90,100],
}

df = pd.DataFrame(data)
print(df)

print(df.corr()) # 상관계수 출력
# 상관관계가 있다고 해서 반드시 인과관계(원인과 결과 관계)가 성립되는 것은 아니다!
# 상관관계 : 두 데이터가 함께 변화하는 관계 ex) 커피 판매량, 아이스크림 판매량
# 인과관계 : 한 변수가 다른 변수의 원인이 되는 관계
