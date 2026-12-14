MINI-PROJET CUDA - VARIANTE G (GROUPE 7)
Heterogeneous Programming - ING3 HPDA

Fichiers :
  sujet.pdf   Énoncé du projet
  sujet.tex   Source LaTeX (nécessite le style cycours.sty original)
  sujet.cu    Squelette du programme CUDA
  sujet.h     Valeurs de référence pour les tests
  job.slurm   Script Slurm pour le premier test

Compléter les cinq parties TODO (1 à 5).
Consulter le recueil CUDA pour la connexion au serveur,
la compilation et l'exécution du programme.

Pour une comparaison stricte CPU/GPU, utiliser la commande
de compilation reproductible du recueil en remplaçant le nom
du fichier source par sujet.cu :

  nvcc -arch=sm_86 -O2 -lineinfo -fmad=false \
      -Xcompiler=-ffp-contract=off sujet.cu -o sujet

Soumettre le premier test :
  sbatch job.slurm

Réaliser les quatre mesures demandées dans l'énoncé uniquement
après validation des résultats. Utiliser Slurm pour toutes les
exécutions sur GPU.
