# Churn Prediction Project

Bu proje, **müşteri churn tahmini** yapmak için geliştirilmiş küçük bir makine öğrenmesi sınıflandırma çalışmasıdır. Veri seti hazır alınmamış, **tarafımdan sentetik olarak oluşturulmuştur**. Proje boyunca veri üretimi, ön işleme, encoding, standardizasyon ve model karşılaştırması yapılarak hem problem çözümü hem de kişisel gelişim hedeflenmiştir.

---

## Veri Seti

Kullanılan değişkenler:

* `age`
* `subscription_period`
* `income`
* `support_request_count`
* `membership_type`
* `center`
* `churn`

Hedef değişken:

* `0` → churn yok
* `1` → churn var

---

## Ön İşleme

Bu projede aşağıdaki veri ön işleme adımları uygulanmıştır:

* Eksik verilerin doldurulması
* Aykırı değer kontrolü
* `membership_type` için **Ordinal Encoding**
* `center` için **One-Hot Encoding**
* Sayısal değişkenler için **Standardization**

Standardize edilen sütunlar:

```python
numeric_columns = [
    "age",
    "subscription_period",
    "income",
    "support_request_count",
]
```

---

## Kullanılan Modeller

Bu problem üzerinde aşağıdaki modeller denenmiştir:

* **Decision Tree**
* **Random Forest**
* **SVM**
* **Polynomial Logistic Regression**

Bu modeller, farklı öğrenme mantıklarını karşılaştırmak için seçilmiştir:

* **Decision Tree**: Yorumlanabilir bir yapı sunduğu için
* **Random Forest**: Ensemble mantığını görmek için
* **SVM**: Ölçek duyarlı güçlü bir sınıflandırıcı olduğu için
* **Polynomial Logistic Regression**: Doğrusal olmayan ilişkileri de yakalayabilmek için

---

## Model Sonuçları

| Model                          | Accuracy | Churn Precision | Churn Recall | Churn F1 |
| ------------------------------ | -------: | --------------: | -----------: | -------: |
| Decision Tree                  | **0.69** |        **0.46** |     **0.60** | **0.52** |
| Random Forest                  |     0.67 |            0.25 |         0.10 |     0.14 |
| SVM                            |     0.61 |            0.38 |     **0.60** |     0.46 |
| Polynomial Logistic Regression |     0.64 |            0.29 |         0.20 |     0.24 |

### Kısa Yorum

Bu sonuçlara göre **Decision Tree**, bu veri seti üzerinde en dengeli modeli vermiştir.
SVM churn sınıfında iyi recall üretse de genel performans açısından Decision Tree’nin gerisinde kalmıştır.
Random Forest ve Polynomial Logistic Regression ise churn sınıfını yakalama konusunda daha zayıf kalmıştır.

---

## Görseller

### 1. Decision Tree Feature Importance

**Decesion Tree algoritmamıza göre kendisinin özniteliklere verdiği önem ve dereceleri gözükmektedir.**

![Decision Tree Feature Importance](images/decision_tree_feature_importance.png)



### 2. Decision Tree Görselleştirmesi


**Decesion Tree algoritmasında karar vermek için kullanılan ağaç yapsının görselleştirilmesi root node leaf yapıları net bir şekilde gözükmektedir**


![Decision Tree Visualization](images/decision_tree_visualization.png)


gini yani trees de node mu yoksa leaf mi olucağını karar vermemizi sağlayan parametre sayesinde elimizdeki yapıyı elde ederiz
---

## Sonuç

Bu proje sayesinde:

* sentetik veri üretme ve burada verilerin ne şekilde nasıl bulanacağını ansıl ilişkiler bulunabileceğini
önceden kavrayabilmiş oldum ,
* veri ön işleme,
* encoding türleri ve ne zaman hangisinin kullanabilceği,
* standardizasyon,
* farklı sınıflandırma algoritmaları,
* confusion matrix ve classification report yorumlama

konularında pratik yapmış bulundum.

Bu problem özelinde en uygun sonuç **Decision Tree** modeliyle elde edilmiştir.



## Kullanılan Teknolojiler

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
*Seaborn
