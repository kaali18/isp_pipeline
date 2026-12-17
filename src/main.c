#include <stdint.h>
#include "xil_printf.h"
#include "isp_fmt.h"
#include "isp_stages.h"
#include "test_data.h"
#include "xtime_l.h"
#include <stdlib.h>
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
	u8 uart_buffer[4];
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
	                    ((u32)uart_buffer[0] << 24);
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

static void print_elapsed_ms(const char *name, XTime elapsed_ticks)
{
    uint64_t elapsed_us = (elapsed_ticks * 1000000ULL) / COUNTS_PER_SECOND;
    int fractional_ms = (int)(elapsed_us % 1000);
    xil_printf("%s: %d.", name, (int)(elapsed_us / 1000));
    if (fractional_ms < 100) xil_printf("0");
    if (fractional_ms < 10) xil_printf("0");
    xil_printf("%d ms\r\n", fractional_ms);
}

static uint16_t dg_buf[N], bnr_buf[N], r_pl[N], g_pl[N], b_pl[N];

int main(void)
{
    int fails = 0;
    uint16_t rq, bq;
    
    XTime start_time, end_time;
	uart_init();
    xil_printf("System CPU clock: %d Hz\r\n", XPAR_CPU_CORTEXA53_0_CPU_CLK_FREQ_HZ);
    xil_printf("hi . send data");
    uint16_t *d = malloc(N * sizeof(*d));
    if(d==NULL){
    	xil_printf("Mem alloc failed \n" );
        return XST_FAILURE;
    }
    uart_recv_fm(N * sizeof(*d), (uint8_t *)d);
    XTime_GetTime(&start_time);
    blc_neon(d, out, TEST_H, TEST_W, TEST_BLACK);
    XTime_GetTime(&end_time);
    print_elapsed_ms("blc_neon", end_time - start_time);
    free(d);
    fails += check("blc_neon", out, test_blc_exp, N);

    XTime_GetTime(&start_time);
    dg_neon(test_blc_exp, dg_buf, N, TEST_GAIN_Q);
    if (bilateral_filter(dg_buf, bnr_buf, 2, 25, TEST_H, TEST_W, SAT) ||
        awb_grey(dg_buf, TEST_H, TEST_W, &rq, &bq)) {
        xil_printf("FAIL BNR/AWB\r\n");
        return XST_FAILURE;
    }
    XTime_GetTime(&end_time);
    print_elapsed_ms("dg_neon+ bnr/awb", end_time - start_time);
    fails += check("dg_neon+bnr/awb", out, test_dg_exp, N);

    XTime_GetTime(&start_time);
    wb_neon(bnr_buf, bnr_buf, TEST_H, TEST_W, rq, bq);
    if (demosaic_neon(bnr_buf, r_pl, g_pl, b_pl, TEST_H, TEST_W)) {
    xil_printf("FAIL demosaic\r\n");
    return XST_FAILURE;
    }
    XTime_GetTime(&end_time);
    print_elapsed_ms("wb_neon+demosaic", end_time - start_time);
    fails += check("wb_neon+demosaic", out, test_dg_exp, N);

    xil_printf(fails ? "\r\nOUTPUT CHECKS FAILED\r\n" : "\r\nOUTPUT CHECKS PASSED\r\n");
    return fails ? XST_FAILURE : XST_SUCCESS;
}
