/* Squelette commun -- un thread par pixel, CUDA C.
 * Deposer sujet.h a cote de ce fichier.
 * Completer les 5 parties TODO ; aucune formule n'est fournie ici.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <math.h>
#include "sujet.h"

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = (call);                                       \
    if (err != cudaSuccess) {                                       \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,            \
                cudaGetErrorString(err));                           \
        exit(EXIT_FAILURE);                                         \
    }                                                               \
} while (0)

double now_ms(void) {
    struct timeval t;
    if (gettimeofday(&t, NULL) != 0) {
        perror("gettimeofday");
        exit(EXIT_FAILURE);
    }
    return 1000.0*t.tv_sec + t.tv_usec/1000.0;
}

/* TODO 1: initialisation, boucle, temporaires, compteur.
 * __host__ __device__ = la meme fonction compilee pour CPU et GPU.
 */
__host__ __device__ int calcul_point(float x, float y) {
    float a = x;          
    float b = y;
    float cr = -0.5f;     
    float ci = 0.5f;
    int k = 0;            

    while (a*a + b*b <= 4.0f && k < KMAX) {
        float na = a*a - b*b + cr;              // nouveau a
        float nb = 2.0f * fabsf(a) * fabsf(b) + ci;  // nouveau b
        a = na;
        b = nb;
        k++;
    }
    return k; /* remplacer par le calcul de votre sujet */
}

/* Position du pixel dans le domaine : fournie, commune aux deux versions. */
__host__ __device__ float coord(int i, int n) {
    return -2.0f + 4.0f*((float)i/(float)n);
}

/* TODO 2: deux boucles imbriquees, appel a calcul_point,
 * stockage dans image[j*nx+i].
 */
void calcul_cpu(int *image, int nx, int ny) {
    for (int j = 0; j < ny; j++) {          
        for (int i = 0; i < nx; i++) {      
            float x = coord(i, nx);
            float y = coord(j, ny);
            image[j*nx + i] = calcul_point(x, y);
        }
    }
}

/* TODO 3: indices globaux, test des bornes,
 * coordonnees, calcul et rangement du resultat.
 */
__global__ void calcul_gpu(int *image, int nx, int ny) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // column of this thread
    int j = blockIdx.y * blockDim.y + threadIdx.y;   // row of this thread

    if (i >= nx || j >= ny) return;                  // thread outside the image

    float x = coord(i, nx);
    float y = coord(j, ny);
    image[j*nx + i] = calcul_point(x, y);
}

/* Chaque test porte sur la fonction ponctuelle, pas sur l'image. */
int test_points(void) {
    const float x[4] = {0.0f, 3.0f, 1.0f, 0.5f};
    const float y[4] = {0.0f, 0.0f, -1.0f, 0.25f};
    const int attendu[4] = {TEST_0, TEST_1, TEST_2, TEST_3};
    int ok = 1;
    for (int k = 0; k < 4; k++) {
        int val = calcul_point(x[k], y[k]);
        if (val != attendu[k]) {
            fprintf(stderr, "Point (%g,%g): %d au lieu de %d\n",
                    x[k], y[k], val, attendu[k]);
            ok = 0;
        }
    }
    return ok;
}

int write_pgm(const char *nom, const int *image, int nx, int ny) {
    FILE *f = fopen(nom, "wb");
    if (!f) { perror(nom); return 0; }
    if (fprintf(f, "P5\n%d %d\n255\n", nx, ny) < 0) {
        fclose(f); return 0;
    }
    size_t n = (size_t)nx*ny;
    for (size_t k = 0; k < n; k++) {
        int gris = 255*image[k]/KMAX;
        if (fputc(gris, f) == EOF) { fclose(f); return 0; }
    }
    return fclose(f) == 0;
}

/* TODO 5 : calculer et afficher les trois indicateurs de l'enonce.
 * Tableau image valide, n = nombre de pixels.
 * Fonction CPU, hors chronometrages.
 */
void afficher_indicateurs(const int *image, size_t n) {
     long long I_total = 0;   // sum of all k
    size_t N_max = 0;        // number of pixels with k == KMAX

    for (size_t p = 0; p < n; p++) {
        I_total += image[p];
        if (image[p] == KMAX) N_max++;
    }

    double I_moy = (double)I_total / (double)n;   // mean, in floating point

    printf("I_total=%lld N_max=%zu I_moy=%.6f\n", I_total, N_max, I_moy);
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s nx ny tx ty\n", argv[0]);
        return EXIT_FAILURE;
    }
    int nx = atoi(argv[1]), ny = atoi(argv[2]);
    int tx = atoi(argv[3]), ty = atoi(argv[4]);
    if (nx < 1 || ny < 1 || nx > 2048 || ny > 2048 ||
        tx < 1 || ty < 1 || tx > 32 || ty > 32 || tx*ty > 1024) {
        fprintf(stderr, "Dimensions hors limites du projet\n");
        return EXIT_FAILURE;
    }
    if (!test_points()) {
        fprintf(stderr, "Completer/corriger TODO 1 avant de continuer.\n");
        return EXIT_FAILURE;
    }

    size_t n = (size_t)nx*ny, bytes = n*sizeof(int);
    int *h_cpu = (int*)malloc(bytes);
    int *h_gpu = (int*)malloc(bytes);
    if (!h_cpu || !h_gpu) {
        fprintf(stderr, "Allocation CPU impossible\n");
        free(h_cpu); free(h_gpu);
        return EXIT_FAILURE;
    }
    for (size_t i=0; i<n; i++) { h_cpu[i] = -1; h_gpu[i] = -1; }

    int *d_image = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_image, bytes));
    /* -1 pour detecter les pixels non traites, hors chronometrage. */
    CUDA_CHECK(cudaMemset(d_image, 0xff, bytes));

    dim3 threads, blocs;
    threads.x = tx; threads.y = ty; threads.z = 1;
    /* TODO 4: calculer les nombres de blocs en x et en y. */
    blocs.x = (nx + tx - 1) / tx;
    blocs.y = (ny + ty - 1) / ty;
    blocs.z = 1;

    cudaEvent_t debut, fin;
    CUDA_CHECK(cudaEventCreate(&debut));
    CUDA_CHECK(cudaEventCreate(&fin));
    /* Prechauffage GPU, puis reinitialisation hors mesure. */
    calcul_gpu<<<blocs, threads>>>(d_image, nx, ny);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(d_image, 0xff, bytes));
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Temps CPU sequentiel : calcul seul. */
    double t0 = now_ms();
    calcul_cpu(h_cpu, nx, ny);
    double t_cpu = now_ms() - t0;

    /* Temps GPU total : kernel, synchronisation et copie D2H.
     * Aucun tableau d'entree H2D : les coordonnees sont calculees sur GPU.
     * Les dimensions de grille et les parametres scalaires sont passes
     * par valeur au lancement.
     */
    t0 = now_ms();
    CUDA_CHECK(cudaEventRecord(debut, 0));
    calcul_gpu<<<blocs, threads>>>(d_image, nx, ny);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(fin, 0));
    CUDA_CHECK(cudaEventSynchronize(fin));
    CUDA_CHECK(cudaMemcpy(h_gpu, d_image, bytes, cudaMemcpyDeviceToHost));
    double t_total = now_ms() - t0;
    float t_kernel = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&t_kernel, debut, fin));

    /* Validation integrale hors chronometrage. */
    size_t invalides=0, differents=0;
    double somme_ecarts=0.0;
    for (size_t i=0; i<n; i++) {
        if (h_cpu[i]<0 || h_cpu[i]>KMAX || h_gpu[i]<0 || h_gpu[i]>KMAX)
            invalides++;
        if (h_cpu[i] != h_gpu[i]) differents++;
        somme_ecarts += fabs((double)h_cpu[i] - (double)h_gpu[i]);
    }
    printf("nx=%d ny=%d tx=%d ty=%d\n",nx,ny,tx,ty);
    printf("CPU_ms=%.6f kernel_ms=%.6f total_ms=%.6f\n",
           t_cpu,t_kernel,t_total);
    printf("invalides=%zu differences=%zu/%zu erreur_moy=%.6f\n",
           invalides,differents,n,somme_ecarts/n);
    printf("H2D=0 D2H=%zu allocation_GPU=%zu octets\n",bytes,bytes);

    int valide = (invalides==0 && differents==0);
    if (valide) {
        afficher_indicateurs(h_gpu, n);
        if (!write_pgm("image.pgm",h_gpu,nx,ny)) {
            fprintf(stderr,"Ecriture PGM impossible\n"); valide=0;
        }
    } else {
        fprintf(stderr, "Validation en echec : verifier les TODO.\n");
    }
    CUDA_CHECK(cudaEventDestroy(debut));
    CUDA_CHECK(cudaEventDestroy(fin));
    CUDA_CHECK(cudaFree(d_image));
    free(h_cpu);
    free(h_gpu);
    if (!valide) return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
