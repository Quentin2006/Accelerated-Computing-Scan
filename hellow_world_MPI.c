#include <stdio.h>
#include <unistd.h>
#include <mpi.h>

int main(int argc, char**argv)
{
	int rank, size;
	char hostname[1024];

	MPI_Init(&argc, &argv);
	
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);

	gethostname(hostname, 1024);

	printf( "Hello from %s process %d of %d\n", hostname, rank, size);

	MPI_Finalize();

	return 0;

}
