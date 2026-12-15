#include <stdint.h>
#include "xil_printf.h"
#include "isp_fmt.h"
#include "isp_stages.h"
#include "test_data.h"

#define N (TEST_H * TEST_W)

#include "xuartps.h"


XUartPs_Config *uartConfig;
XUartPs uartobj;


int uart_init()
{
    uartConfig = XUartPs_LookupConfig(XPAR_PSU_UART_0_DEVICE_ID);
    xil_printf("uart config obj created\n");
    int status = XUartPs_CfgInitialize(&uartobj, uartConfig, uartConfig->BaseAddress);


    if (status != XST_SUCCESS)
    {
        xil_printf("error on baud init \n");
        return XST_FAILURE;
    }
    xil_printf("uart init success \n");
    status = XUartPs_SetBaudRate(&uartobj, 115200);


    if (status != XST_SUCCESS)
    {
        xil_printf("error on baud init \n");
        return XST_FAILURE;
    }
    xil_printf("uart baud rate set success \n");
    xil_printf("Baud rate set \n");
    return status;
}


void uart_recv_32(int num_double_word, u32 *destination){
	u8 uart_buffer[3];
	    u32 total_recieved_bytes = 0;


	    while (total_recieved_bytes < num_double_word){
	        uart_buffer[0] = 0;
	        uart_buffer[1] = 0;
	        uart_buffer[2] = 0;
	        uart_buffer[3] = 0;
	        while (XUartPs_Recv(&uartobj, &uart_buffer[0], 1) == 0)
	            ;


	        for (int i = 1; i < 4; i++)
	        {
	            while (XUartPs_Recv(&uartobj, &uart_buffer[i], 1) == 0)
	            {
	            }
	        }


	        u32 value = (uart_buffer[3]) |
	                    (uart_buffer[2] << 8) |
	                    (uart_buffer[1] << 16) |
	                    (uart_buffer[0] << 24);
	        *(destination + total_recieved_bytes) = value;


	        total_recieved_bytes += 1;
	    }
	}


void uart_recv_fm(int num_double_word, u8  *destination){


	u32 total_recieved_bytes = 0;
		u32 recieved_bytes = 0;
//		xil_printf("destination : %0x \n", destination);
		while (total_recieved_bytes < num_double_word){


		recieved_bytes = XUartPs_Recv(&uartobj,(u8*)&destination[total_recieved_bytes],1);
		total_recieved_bytes = total_recieved_bytes + recieved_bytes;
		    //if(total_recieved_bytes>0)
		    //printf("total %d\n",total_recieved_bytes);
		}


}

static uint16_t out[N] __attribute__((aligned(16)));

static int check(const char *name, const uint16_t *got, const uint16_t *exp, int n)
{
   for (int i = 0; i < n; i++) {
       if (got[i] != exp[i]) {
           xil_printf("FAIL %s at %d: got %d exp %d\r\n", name, i, got[i], exp[i]);
           return 1;
       }
   }
   xil_printf("PASS %s\r\n", name);
   return 0;
}

int main(void)
{
    int fails = 0;
	uart_init();
    xil_printf("hi . send data");
    uint8_t *d = malloc(sizeof(uint8_t)*24576);
    if(d==NULL){
    	xil_printf("Mem alloc failed \n" );
    }
    uart_recv_fm(24576, d);
    blc_neon(d, out, TEST_H, TEST_W, TEST_BLACK);
    fails += check("blc_neon", out, test_blc_exp, N);

    dg_neon(test_blc_exp, out, N, TEST_GAIN_Q);
    fails += check("dg_neon", out, test_dg_exp, N);

    xil_printf(fails ? "SOME TESTS FAILED\r\n" : "ALL PASSED\r\n");
    // for(int i=0; i<6; i++){
    // 	xil_printf("%d",d[i]);
    // }
    return 0;
}
