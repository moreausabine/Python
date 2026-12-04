# TD Motifs fréquents et règles d’association


**Question 1** : Considérant un seuil de couverture égal à 5, quels sont les motifs fréquents que l'algorithme Apriori permettra d'extraire ?

A quoi correspond le seuil de couverture : nombre minmal qu'il doit y avoir les motifs de n'importe quelle taille (ici pour un fréquent de taille 1 on exclue la poire)

* motifs fréquents de taille 1 : Fraise, Banane, Citron, Pomme, Raisin et Orange
* motifs fréquents de taille 2 : Banane et orange (5) ; Citron et Pommme (5) ; Citron et orange (5) ; Pomme et Orange (5)
* motifs fréquents de taille 3 : que CPO (Citron/Pomme et Orange) de présent à 4 endroits donc pas assez (on s'arrête)

--> fonctionnement de l'algorithme Apriori

Construire l'arbre



**Question 2** : Quelle est la confiance des différentes règles que l'on peut produire à partir des motifs fréquents obtenus précédemment ?

on ne peut construire que des règles de 2 trucs (avec 1 impossible de mettre un fruit avant ou après eyt on a pas plus que 3)

- B -> O : confiance de 5/8
- O -> B : confiance de 5/10
- C -> P
- P -> C
- C -> O
- O -> C
- P -> O
- O -> P

Comment on calcule la confiance ???
